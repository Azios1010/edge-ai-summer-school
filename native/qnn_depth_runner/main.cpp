#include <QnnCommon.h>
#include <QnnDevice.h>
#include <QnnInterface.h>
#include <QnnTypes.h>
#include <HTP/QnnHtpDevice.h>
#include <HTP/QnnHtpPerfInfrastructure.h>
#include <System/QnnSystemInterface.h>

#include <dlfcn.h>
#include <unistd.h>

#include <chrono>
#include <algorithm>
#include <cmath>
#include <cerrno>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr size_t kInputElements = 1ULL * 518 * 518 * 3;
constexpr size_t kOutputElements = 1ULL * 1 * 518 * 518;

using QnnInterfaceGetProvidersFn = Qnn_ErrorHandle_t (*)(const QnnInterface_t***, uint32_t*);
using QnnSystemInterfaceGetProvidersFn =
    Qnn_ErrorHandle_t (*)(const QnnSystemInterface_t***, uint32_t*);

struct Options {
  std::string context_path;
  std::string backend_path;
  std::string system_path;
  size_t input_elements = kInputElements;
  size_t output_elements = kOutputElements;
  bool raw_io = false;
  bool verbose = false;
  uint64_t report_every = 0;
};

[[noreturn]] void fail(const std::string& message) { throw std::runtime_error(message); }

void qnn_log_callback(const char* format,
                      QnnLog_Level_t level,
                      uint64_t timestamp,
                      va_list arguments) {
  std::fprintf(stderr, "[QNN level=%d timestamp=%llu] ", static_cast<int>(level),
               static_cast<unsigned long long>(timestamp));
  std::vfprintf(stderr, format, arguments);
  std::fputc('\n', stderr);
}

Options parse_options(int argc, char** argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string arg(argv[i]);
    auto value = [&](const char* name) -> std::string {
      if (++i >= argc) fail(std::string("Missing value for ") + name);
      return argv[i];
    };
    if (arg == "--context") {
      options.context_path = value("--context");
    } else if (arg == "--backend") {
      options.backend_path = value("--backend");
    } else if (arg == "--system") {
      options.system_path = value("--system");
    } else if (arg == "--input-elements") {
      options.input_elements = std::stoull(value("--input-elements"));
    } else if (arg == "--output-elements") {
      options.output_elements = std::stoull(value("--output-elements"));
    } else if (arg == "--raw-io") {
      options.raw_io = true;
    } else if (arg == "--verbose") {
      options.verbose = true;
    } else if (arg == "--report-every") {
      options.report_every = std::stoull(value("--report-every"));
    } else if (arg == "--help") {
      std::fprintf(
          stderr,
          "usage: qnn_depth_runner --context FILE --backend libQnnHtp.so "
          "--system libQnnSystem.so [--input-elements N] [--output-elements N] [--raw-io] "
          "[--verbose] [--report-every N]\n"
          "The default stdin/stdout protocol is float32 with metadata-driven "
          "conversion. --raw-io transfers native tensor bytes unchanged.\n");
      std::exit(0);
    } else {
      fail("Unknown argument: " + arg);
    }
  }
  if (options.context_path.empty() || options.backend_path.empty() || options.system_path.empty()) {
    fail("--context, --backend and --system are required");
  }
  if (options.input_elements == 0 || options.output_elements == 0) {
    fail("--input-elements and --output-elements must be positive");
  }
  return options;
}

class SharedLibrary {
 public:
  explicit SharedLibrary(const std::string& path, bool export_symbols = false)
      : path_(path),
        handle_(dlopen(path.c_str(),
                       RTLD_NOW | (export_symbols ? RTLD_GLOBAL : RTLD_LOCAL))) {
    if (!handle_) fail("dlopen failed for " + path + ": " + dlerror());
  }
  ~SharedLibrary() {
    if (handle_) dlclose(handle_);
  }
  SharedLibrary(const SharedLibrary&) = delete;
  SharedLibrary& operator=(const SharedLibrary&) = delete;

  template <typename T>
  T symbol(const char* name) const {
    dlerror();
    void* address = dlsym(handle_, name);
    const char* error = dlerror();
    if (error || !address) fail("dlsym failed for " + path_ + "::" + name + ": " + (error ? error : "null"));
    return reinterpret_cast<T>(address);
  }

 private:
  std::string path_;
  void* handle_ = nullptr;
};

std::vector<uint8_t> read_binary(const std::string& path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) fail("Cannot open context binary: " + path);
  const std::streamsize size = file.tellg();
  if (size <= 0) fail("Context binary is empty: " + path);
  file.seekg(0, std::ios::beg);
  std::vector<uint8_t> bytes(static_cast<size_t>(size));
  if (!file.read(reinterpret_cast<char*>(bytes.data()), size)) fail("Failed to read context binary: " + path);
  return bytes;
}

struct GraphMetadataView {
  const char* name = nullptr;
  const Qnn_Tensor_t* inputs = nullptr;
  uint32_t input_count = 0;
  const Qnn_Tensor_t* outputs = nullptr;
  uint32_t output_count = 0;
};

std::pair<const QnnSystemContext_GraphInfo_t*, uint32_t> graph_array(
    const QnnSystemContext_BinaryInfo_t* info) {
  if (!info) fail("QNN returned null binary metadata");
  switch (info->version) {
    case QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1:
      return {info->contextBinaryInfoV1.graphs, info->contextBinaryInfoV1.numGraphs};
    case QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2:
      return {info->contextBinaryInfoV2.graphs, info->contextBinaryInfoV2.numGraphs};
    case QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_3:
      return {info->contextBinaryInfoV3.graphs, info->contextBinaryInfoV3.numGraphs};
    default:
      fail("Unsupported QNN system-context binary metadata version: " +
           std::to_string(static_cast<int>(info->version)));
  }
}

GraphMetadataView graph_view(const QnnSystemContext_GraphInfo_t& graph) {
  switch (graph.version) {
    case QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1:
      return {graph.graphInfoV1.graphName,
              graph.graphInfoV1.graphInputs,
              graph.graphInfoV1.numGraphInputs,
              graph.graphInfoV1.graphOutputs,
              graph.graphInfoV1.numGraphOutputs};
    case QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_3:
      return {graph.graphInfoV3.graphName,
              graph.graphInfoV3.graphInputs,
              graph.graphInfoV3.numGraphInputs,
              graph.graphInfoV3.graphOutputs,
              graph.graphInfoV3.numGraphOutputs};
    default:
      fail("Unsupported QNN graph metadata version: " +
           std::to_string(static_cast<int>(graph.version)));
  }
}

struct TensorFields {
  const char* name;
  Qnn_DataType_t data_type;
  Qnn_QuantizeParams_t quantize_params;
  uint32_t rank;
  const uint32_t* dimensions;
};

TensorFields tensor_fields(const Qnn_Tensor_t& tensor) {
  switch (tensor.version) {
    case QNN_TENSOR_VERSION_1:
      return {tensor.v1.name, tensor.v1.dataType, tensor.v1.quantizeParams,
              tensor.v1.rank, tensor.v1.dimensions};
    case QNN_TENSOR_VERSION_2:
      return {tensor.v2.name, tensor.v2.dataType, tensor.v2.quantizeParams,
              tensor.v2.rank, tensor.v2.dimensions};
    default:
      fail("Unsupported QNN tensor version: " + std::to_string(static_cast<int>(tensor.version)));
  }
}

class TensorBinding {
 public:
  explicit TensorBinding(const Qnn_Tensor_t& source, size_t required_elements)
      : tensor_(source), elements_(required_elements) {
    const TensorFields fields = tensor_fields(source);
    name_ = fields.name ? fields.name : "";
    data_type_ = fields.data_type;
    quantize_params_ = fields.quantize_params;
    dimensions_.assign(fields.dimensions, fields.dimensions + fields.rank);
    uint64_t elements = 1;
    for (uint32_t dimension : dimensions_) elements *= dimension;
    if (elements != required_elements) {
      fail("Tensor " + name_ + " element count mismatch: metadata=" + std::to_string(elements) +
           " expected=" + std::to_string(required_elements));
    }
    element_bytes_ = element_size(data_type_);
    data_.resize(elements_ * element_bytes_);
    validate_quantization();
    bind_owned_fields();
  }

  Qnn_Tensor_t* tensor() { return &tensor_; }
  void* data() { return data_.data(); }
  const void* data() const { return data_.data(); }
  size_t bytes() const { return data_.size(); }
  size_t float_bytes() const { return elements_ * sizeof(float); }
  const std::string& name() const { return name_; }
  const std::vector<uint32_t>& dimensions() const { return dimensions_; }

  void copy_from_float(const float* source) {
    if (data_type_ == QNN_DATATYPE_FLOAT_32) {
      std::memcpy(data_.data(), source, float_bytes());
      return;
    }
    const auto [scale, offset] = scale_offset();
    switch (data_type_) {
      case QNN_DATATYPE_UFIXED_POINT_8:
        quantize<uint8_t>(source, scale, offset);
        return;
      case QNN_DATATYPE_UFIXED_POINT_16:
        quantize<uint16_t>(source, scale, offset);
        return;
      case QNN_DATATYPE_UFIXED_POINT_32:
        quantize<uint32_t>(source, scale, offset);
        return;
      case QNN_DATATYPE_SFIXED_POINT_8:
        quantize<int8_t>(source, scale, offset);
        return;
      case QNN_DATATYPE_SFIXED_POINT_16:
        quantize<int16_t>(source, scale, offset);
        return;
      case QNN_DATATYPE_SFIXED_POINT_32:
        quantize<int32_t>(source, scale, offset);
        return;
      default:
        fail("Unsupported input tensor datatype for float protocol: " +
             std::to_string(static_cast<int>(data_type_)));
    }
  }

  void copy_to_float(float* destination) const {
    if (data_type_ == QNN_DATATYPE_FLOAT_32) {
      std::memcpy(destination, data_.data(), float_bytes());
      return;
    }
    const auto [scale, offset] = scale_offset();
    switch (data_type_) {
      case QNN_DATATYPE_UFIXED_POINT_8:
        dequantize<uint8_t>(destination, scale, offset);
        return;
      case QNN_DATATYPE_UFIXED_POINT_16:
        dequantize<uint16_t>(destination, scale, offset);
        return;
      case QNN_DATATYPE_UFIXED_POINT_32:
        dequantize<uint32_t>(destination, scale, offset);
        return;
      case QNN_DATATYPE_SFIXED_POINT_8:
        dequantize<int8_t>(destination, scale, offset);
        return;
      case QNN_DATATYPE_SFIXED_POINT_16:
        dequantize<int16_t>(destination, scale, offset);
        return;
      case QNN_DATATYPE_SFIXED_POINT_32:
        dequantize<int32_t>(destination, scale, offset);
        return;
      default:
        fail("Unsupported output tensor datatype for float protocol: " +
             std::to_string(static_cast<int>(data_type_)));
    }
  }

 private:
  static size_t element_size(Qnn_DataType_t data_type) {
    switch (data_type) {
      case QNN_DATATYPE_FLOAT_32:
      case QNN_DATATYPE_UFIXED_POINT_32:
      case QNN_DATATYPE_SFIXED_POINT_32:
        return 4;
      case QNN_DATATYPE_UFIXED_POINT_16:
      case QNN_DATATYPE_SFIXED_POINT_16:
        return 2;
      case QNN_DATATYPE_UFIXED_POINT_8:
      case QNN_DATATYPE_SFIXED_POINT_8:
        return 1;
      default:
        fail("Unsupported QNN tensor datatype: " +
             std::to_string(static_cast<int>(data_type)));
    }
  }

  void validate_quantization() const {
    if (data_type_ == QNN_DATATYPE_FLOAT_32) return;
    if (quantize_params_.quantizationEncoding != QNN_QUANTIZATION_ENCODING_SCALE_OFFSET &&
        quantize_params_.quantizationEncoding != QNN_QUANTIZATION_ENCODING_BW_SCALE_OFFSET) {
      fail("Tensor " + name_ + " requires unsupported quantization encoding " +
           std::to_string(static_cast<int>(quantize_params_.quantizationEncoding)));
    }
    const auto [scale, unused_offset] = scale_offset();
    (void)unused_offset;
    if (!(scale > 0.0f) || !std::isfinite(scale)) {
      fail("Tensor " + name_ + " has an invalid quantization scale");
    }
  }

  std::pair<float, int32_t> scale_offset() const {
    if (quantize_params_.quantizationEncoding == QNN_QUANTIZATION_ENCODING_SCALE_OFFSET) {
      return {quantize_params_.scaleOffsetEncoding.scale,
              quantize_params_.scaleOffsetEncoding.offset};
    }
    if (quantize_params_.quantizationEncoding == QNN_QUANTIZATION_ENCODING_BW_SCALE_OFFSET) {
      return {quantize_params_.bwScaleOffsetEncoding.scale,
              quantize_params_.bwScaleOffsetEncoding.offset};
    }
    fail("Tensor " + name_ + " has no supported scale-offset quantization");
  }

  template <typename T>
  void quantize(const float* source, float scale, int32_t offset) {
    auto* destination = reinterpret_cast<T*>(data_.data());
    const double minimum = static_cast<double>(std::numeric_limits<T>::lowest());
    const double maximum = static_cast<double>(std::numeric_limits<T>::max());
    for (size_t i = 0; i < elements_; ++i) {
      double value = std::round(static_cast<double>(source[i]) / scale - offset);
      value = std::max(minimum, std::min(maximum, value));
      destination[i] = static_cast<T>(value);
    }
  }

  template <typename T>
  void dequantize(float* destination, float scale, int32_t offset) const {
    const auto* source = reinterpret_cast<const T*>(data_.data());
    for (size_t i = 0; i < elements_; ++i) {
      destination[i] = (static_cast<float>(source[i]) + offset) * scale;
    }
  }

  void bind_owned_fields() {
    Qnn_ClientBuffer_t client_buffer{data_.data(), static_cast<uint32_t>(bytes())};
    if (tensor_.version == QNN_TENSOR_VERSION_1) {
      tensor_.v1.name = name_.c_str();
      tensor_.v1.dimensions = dimensions_.data();
      tensor_.v1.memType = QNN_TENSORMEMTYPE_RAW;
      tensor_.v1.clientBuf = client_buffer;
    } else {
      tensor_.v2.name = name_.c_str();
      tensor_.v2.dimensions = dimensions_.data();
      tensor_.v2.memType = QNN_TENSORMEMTYPE_RAW;
      tensor_.v2.clientBuf = client_buffer;
      if (tensor_.v2.isDynamicDimensions) {
        dynamic_dimensions_.assign(tensor_.v2.isDynamicDimensions,
                                   tensor_.v2.isDynamicDimensions + dimensions_.size());
        tensor_.v2.isDynamicDimensions = dynamic_dimensions_.data();
      }
    }
  }

  Qnn_Tensor_t tensor_{};
  std::string name_;
  Qnn_DataType_t data_type_ = QNN_DATATYPE_UNDEFINED;
  Qnn_QuantizeParams_t quantize_params_ = QNN_QUANTIZE_PARAMS_INIT;
  std::vector<uint32_t> dimensions_;
  std::vector<uint8_t> dynamic_dimensions_;
  size_t elements_ = 0;
  size_t element_bytes_ = 0;
  std::vector<uint8_t> data_;
};

enum class ReadStatus { kComplete, kCleanEof, kShortEof, kError };

ReadStatus read_exact(int fd, void* destination, size_t bytes) {
  auto* output = static_cast<uint8_t*>(destination);
  size_t offset = 0;
  while (offset < bytes) {
    const ssize_t count = ::read(fd, output + offset, bytes - offset);
    if (count > 0) {
      offset += static_cast<size_t>(count);
      continue;
    }
    if (count == 0) return offset == 0 ? ReadStatus::kCleanEof : ReadStatus::kShortEof;
    if (errno == EINTR) continue;
    return ReadStatus::kError;
  }
  return ReadStatus::kComplete;
}

bool write_exact(int fd, const void* source, size_t bytes) {
  const auto* input = static_cast<const uint8_t*>(source);
  size_t offset = 0;
  while (offset < bytes) {
    const ssize_t count = ::write(fd, input + offset, bytes - offset);
    if (count > 0) {
      offset += static_cast<size_t>(count);
      continue;
    }
    if (count < 0 && errno == EINTR) continue;
    return false;
  }
  return true;
}

std::string shape_string(const std::vector<uint32_t>& shape) {
  std::string result = "[";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i) result += ",";
    result += std::to_string(shape[i]);
  }
  return result + "]";
}

class QnnRunner {
 public:
  explicit QnnRunner(const Options& options)
      : options_(options),
        // Qualcomm's QNN sample loader exposes backend symbols globally so
        // dynamically loaded HTP stub/FastRPC components can resolve them.
        backend_library_(options.backend_path, true),
        system_library_(options.system_path),
        context_binary_(read_binary(options.context_path)) {
    load_interfaces();
    initialize_runtime();
    load_context_once();
  }

  ~QnnRunner() {
    if (context_ && qnn_.contextFree) qnn_.contextFree(context_, nullptr);
    if (perf_infrastructure_ && power_config_id_ != 0) {
      perf_infrastructure_->destroyPowerConfigId(power_config_id_);
      power_config_id_ = 0;
    }
    if (device_ && qnn_.deviceFree) qnn_.deviceFree(device_);
    if (backend_ && qnn_.backendFree) qnn_.backendFree(backend_);
    if (log_ && qnn_.logFree) qnn_.logFree(log_);
  }

  void run() {
    std::fprintf(stderr,
                 "QNN_PERSISTENT_READY backend=HTP graph=%s input=%s output=%s "
                 "protocol=%s context_loads=1\n",
                 graph_name_.c_str(), shape_string(input_->dimensions()).c_str(),
                 shape_string(output_->dimensions()).c_str(),
                 options_.raw_io ? "native" : "float32");
    std::fflush(stderr);

    uint64_t frame = 0;
    double execute_total_ms = 0.0;
    std::vector<float> input_float(options_.input_elements);
    std::vector<float> output_float(options_.output_elements);
    while (true) {
      const ReadStatus status = options_.raw_io
                                    ? read_exact(STDIN_FILENO, input_->data(), input_->bytes())
                                    : read_exact(STDIN_FILENO, input_float.data(),
                                                 input_->float_bytes());
      if (status == ReadStatus::kCleanEof) break;
      if (status == ReadStatus::kShortEof) fail("stdin closed in the middle of an input tensor");
      if (status == ReadStatus::kError) fail("stdin read failed: " + std::string(std::strerror(errno)));
      if (!options_.raw_io) input_->copy_from_float(input_float.data());

      const auto start = std::chrono::steady_clock::now();
      const Qnn_ErrorHandle_t execute_status = qnn_.graphExecute(
          graph_, input_->tensor(), 1, output_->tensor(), 1, nullptr, nullptr);
      const double execute_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
      if (execute_status != QNN_GRAPH_NO_ERROR) {
        fail("QnnGraph_execute failed with status " + std::to_string(execute_status));
      }

      ++frame;
      execute_total_ms += execute_ms;
      if (options_.verbose &&
          (options_.report_every == 0 || frame % options_.report_every == 0)) {
        std::fprintf(stderr, "QNN_EXECUTE frame=%llu qnn_execute_ms=%.3f\n",
                     static_cast<unsigned long long>(frame), execute_ms);
        std::fflush(stderr);
      }
      if (!options_.raw_io) output_->copy_to_float(output_float.data());
      const void* output_data = options_.raw_io ? output_->data() : output_float.data();
      const size_t output_bytes =
          options_.raw_io ? output_->bytes() : output_->float_bytes();
      if (!write_exact(STDOUT_FILENO, output_data, output_bytes)) {
        fail("stdout write failed: " + std::string(std::strerror(errno)));
      }
    }

    const double average = frame ? execute_total_ms / static_cast<double>(frame) : 0.0;
    std::fprintf(stderr, "QNN_PERSISTENT_SHUTDOWN executions=%llu average_qnn_execute_ms=%.3f\n",
                 static_cast<unsigned long long>(frame), average);
  }

 private:
  void load_interfaces() {
    const auto get_qnn_providers =
        backend_library_.symbol<QnnInterfaceGetProvidersFn>("QnnInterface_getProviders");
    const QnnInterface_t** providers = nullptr;
    uint32_t provider_count = 0;
    if (get_qnn_providers(&providers, &provider_count) != QNN_SUCCESS || !providers || provider_count == 0) {
      fail("QnnInterface_getProviders returned no providers");
    }
    bool found = false;
    for (uint32_t i = 0; i < provider_count; ++i) {
      if (providers[i]->apiVersion.coreApiVersion.major == QNN_API_VERSION_MAJOR &&
          providers[i]->apiVersion.coreApiVersion.minor >= QNN_API_VERSION_MINOR) {
        qnn_ = providers[i]->QNN_INTERFACE_VER_NAME;
        std::fprintf(stderr, "QNN core interface: runtime=%u.%u.%u headers=%u.%u.%u\n",
                     providers[i]->apiVersion.coreApiVersion.major,
                     providers[i]->apiVersion.coreApiVersion.minor,
                     providers[i]->apiVersion.coreApiVersion.patch,
                     QNN_API_VERSION_MAJOR, QNN_API_VERSION_MINOR, QNN_API_VERSION_PATCH);
        found = true;
        break;
      }
    }
    if (!found) fail("No compatible QNN core interface provider");

    const auto get_system_providers = system_library_.symbol<QnnSystemInterfaceGetProvidersFn>(
        "QnnSystemInterface_getProviders");
    const QnnSystemInterface_t** system_providers = nullptr;
    uint32_t system_provider_count = 0;
    if (get_system_providers(&system_providers, &system_provider_count) != QNN_SUCCESS ||
        !system_providers || system_provider_count == 0) {
      fail("QnnSystemInterface_getProviders returned no providers");
    }
    found = false;
    for (uint32_t i = 0; i < system_provider_count; ++i) {
      if (system_providers[i]->systemApiVersion.major == QNN_SYSTEM_API_VERSION_MAJOR &&
          system_providers[i]->systemApiVersion.minor >= QNN_SYSTEM_API_VERSION_MINOR) {
        system_ = system_providers[i]->QNN_SYSTEM_INTERFACE_VER_NAME;
        found = true;
        break;
      }
    }
    if (!found) fail("No compatible QNN system interface provider");
  }

  void initialize_runtime() {
    if (!qnn_.logCreate || qnn_.logCreate(qnn_log_callback, QNN_LOG_LEVEL_WARN, &log_) != QNN_SUCCESS) {
      fail("QnnLog_create failed");
    }
    if (!qnn_.backendCreate || qnn_.backendCreate(log_, nullptr, &backend_) != QNN_BACKEND_NO_ERROR) {
      fail("QnnBackend_create failed");
    }
    if (qnn_.deviceCreate) {
      const Qnn_ErrorHandle_t status = qnn_.deviceCreate(log_, nullptr, &device_);
      if (status != QNN_SUCCESS && status != QNN_DEVICE_ERROR_UNSUPPORTED_FEATURE) {
        fail("QnnDevice_create failed with status " + std::to_string(status));
      }
    }
    configure_high_performance();
  }

  void configure_high_performance() {
    if (!qnn_.deviceGetInfrastructure) {
      std::fprintf(stderr, "WARNING: HTP performance infrastructure is unavailable\n");
      return;
    }
    QnnDevice_Infrastructure_t infrastructure = nullptr;
    const Qnn_ErrorHandle_t infrastructure_status = qnn_.deviceGetInfrastructure(&infrastructure);
    if (infrastructure_status != QNN_SUCCESS || !infrastructure) {
      std::fprintf(stderr, "WARNING: deviceGetInfrastructure failed with status %u\n",
                   static_cast<unsigned>(infrastructure_status));
      return;
    }
    auto* htp_infrastructure = static_cast<QnnHtpDevice_Infrastructure_t*>(infrastructure);
    perf_infrastructure_ = &htp_infrastructure->perfInfra;
    const Qnn_ErrorHandle_t create_status =
        perf_infrastructure_->createPowerConfigId(0, 0, &power_config_id_);
    if (create_status != QNN_SUCCESS) {
      perf_infrastructure_ = nullptr;
      power_config_id_ = 0;
      std::fprintf(stderr, "WARNING: createPowerConfigId failed with status %u\n",
                   static_cast<unsigned>(create_status));
      return;
    }

    QnnHtpPerfInfrastructure_PowerConfig_t dcvs{};
    dcvs.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
    dcvs.dcvsV3Config.contextId = power_config_id_;
    dcvs.dcvsV3Config.setDcvsEnable = 1;
    dcvs.dcvsV3Config.dcvsEnable = 0;
    dcvs.dcvsV3Config.powerMode = QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE;
    dcvs.dcvsV3Config.setSleepLatency = 1;
    dcvs.dcvsV3Config.sleepLatency = 100;
    dcvs.dcvsV3Config.setSleepDisable = 1;
    dcvs.dcvsV3Config.sleepDisable = 1;
    dcvs.dcvsV3Config.setBusParams = 1;
    dcvs.dcvsV3Config.busVoltageCornerMin = DCVS_VOLTAGE_VCORNER_TURBO;
    dcvs.dcvsV3Config.busVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_TURBO;
    dcvs.dcvsV3Config.busVoltageCornerMax = DCVS_VOLTAGE_VCORNER_TURBO;
    dcvs.dcvsV3Config.setCoreParams = 1;
    dcvs.dcvsV3Config.coreVoltageCornerMin = DCVS_VOLTAGE_VCORNER_TURBO;
    dcvs.dcvsV3Config.coreVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_TURBO;
    dcvs.dcvsV3Config.coreVoltageCornerMax = DCVS_VOLTAGE_VCORNER_TURBO;

    QnnHtpPerfInfrastructure_PowerConfig_t rpc_latency{};
    rpc_latency.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_CONTROL_LATENCY;
    rpc_latency.rpcControlLatencyConfig = 100;

    QnnHtpPerfInfrastructure_PowerConfig_t rpc_polling{};
    rpc_polling.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_RPC_POLLING_TIME;
    rpc_polling.rpcPollingTimeConfig = 9999;

    const QnnHtpPerfInfrastructure_PowerConfig_t* configs[] = {
        &dcvs, &rpc_latency, &rpc_polling, nullptr};
    const Qnn_ErrorHandle_t set_status =
        perf_infrastructure_->setPowerConfig(power_config_id_, configs);
    if (set_status != QNN_SUCCESS) {
      std::fprintf(stderr, "WARNING: sustained high-performance profile failed with status %u\n",
                   static_cast<unsigned>(set_status));
      return;
    }
    std::fprintf(stderr,
                 "HTP performance profile: sustained_high_performance rpc_latency_us=100 "
                 "rpc_polling_us=9999\n");
  }

  void load_context_once() {
    if (!system_.systemContextCreate || !system_.systemContextGetBinaryInfo ||
        !system_.systemContextFree) {
      fail("QNN system interface is missing context-binary functions");
    }
    QnnSystemContext_Handle_t system_context = nullptr;
    if (system_.systemContextCreate(&system_context) != QNN_SUCCESS || !system_context) {
      fail("QnnSystemContext_create failed");
    }
    const QnnSystemContext_BinaryInfo_t* binary_info = nullptr;
    Qnn_ContextBinarySize_t binary_info_size = 0;
    const Qnn_ErrorHandle_t metadata_status = system_.systemContextGetBinaryInfo(
        system_context, context_binary_.data(), context_binary_.size(), &binary_info,
        &binary_info_size);
    if (metadata_status != QNN_SUCCESS) {
      system_.systemContextFree(system_context);
      fail("QnnSystemContext_getBinaryInfo failed with status " +
           std::to_string(metadata_status));
    }

    const auto [graphs, graph_count] = graph_array(binary_info);
    if (!graphs || graph_count != 1) {
      system_.systemContextFree(system_context);
      fail("Persistent runner requires exactly one graph; metadata reported " +
           std::to_string(graph_count));
    }
    const GraphMetadataView metadata = graph_view(graphs[0]);
    if (!metadata.name || metadata.input_count != 1 || metadata.output_count != 1) {
      system_.systemContextFree(system_context);
      fail("Persistent graph must contain exactly one input and one output tensor");
    }
    graph_name_ = metadata.name;
    input_ = std::make_unique<TensorBinding>(metadata.inputs[0], options_.input_elements);
    output_ = std::make_unique<TensorBinding>(metadata.outputs[0], options_.output_elements);
    system_.systemContextFree(system_context);

    if (!qnn_.contextCreateFromBinary) fail("QnnContext_createFromBinary is unavailable");
    const Qnn_ErrorHandle_t context_status = qnn_.contextCreateFromBinary(
        backend_, device_, nullptr, context_binary_.data(), context_binary_.size(), &context_, nullptr);
    if (context_status != QNN_CONTEXT_NO_ERROR || !context_) {
      fail("QnnContext_createFromBinary failed with status " + std::to_string(context_status));
    }
    if (!qnn_.graphRetrieve || qnn_.graphRetrieve(context_, graph_name_.c_str(), &graph_) != QNN_SUCCESS ||
        !graph_) {
      fail("QnnGraph_retrieve failed for graph " + graph_name_);
    }

    std::fprintf(stderr,
                 "Context loaded once: bytes=%zu graph=%s input=%s(%zu native bytes, %zu float bytes) "
                 "output=%s(%zu native bytes, %zu float bytes)\n",
                 context_binary_.size(), graph_name_.c_str(), input_->name().c_str(), input_->bytes(),
                 input_->float_bytes(), output_->name().c_str(), output_->bytes(),
                 output_->float_bytes());
  }

  Options options_;
  SharedLibrary backend_library_;
  SharedLibrary system_library_;
  std::vector<uint8_t> context_binary_;
  QNN_INTERFACE_VER_TYPE qnn_{};
  QNN_SYSTEM_INTERFACE_VER_TYPE system_{};
  Qnn_LogHandle_t log_ = nullptr;
  Qnn_BackendHandle_t backend_ = nullptr;
  Qnn_DeviceHandle_t device_ = nullptr;
  Qnn_ContextHandle_t context_ = nullptr;
  Qnn_GraphHandle_t graph_ = nullptr;
  QnnHtpDevice_PerfInfrastructure_t* perf_infrastructure_ = nullptr;
  uint32_t power_config_id_ = 0;
  std::string graph_name_;
  std::unique_ptr<TensorBinding> input_;
  std::unique_ptr<TensorBinding> output_;
};

}  // namespace

int main(int argc, char** argv) {
  // stdout is exclusively the fixed-size float32 output protocol.
  try {
    const Options options = parse_options(argc, argv);
    QnnRunner runner(options);
    runner.run();
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "QNN_PERSISTENT_FATAL: %s\n", error.what());
    std::fflush(stderr);
    return 1;
  }
}
