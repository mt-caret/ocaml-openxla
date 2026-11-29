#include "openxla.h"

#include <cstring>
#include <cstdio>
#include <exception>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "xla/hlo/builder/xla_builder.h"
#include "xla/literal.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/pjrt/plugin/xla_cpu/cpu_client_options.h"
#include "xla/pjrt/plugin/xla_cpu/xla_cpu_pjrt_client.h"
#include "xla/shape_util.h"

namespace {
thread_local char last_error[4096];
using Client = std::shared_ptr<xla::PjRtClient>;
struct Builder {
  explicit Builder(const char* name) : value(name) {}
  xla::XlaBuilder value;
  bool built = false;
  int64_t parameter_count = 0;
  int64_t max_parameter = -1;
};
using BuilderRef = std::shared_ptr<Builder>;
struct Op { BuilderRef builder; xla::XlaOp value; };
struct Buffer { Client client; std::unique_ptr<xla::PjRtBuffer> value; };
struct Executable {
  Client client;
  std::unique_ptr<xla::PjRtLoadedExecutable> value;
  xla::ProgramShape shape;
};

template <typename F> int Guard(F f) {
  try {
    absl::Status status = f();
    if (status.ok()) return 0;
    std::snprintf(last_error, sizeof(last_error), "%s", status.ToString().c_str());
  } catch (const std::exception& e) {
    std::snprintf(last_error, sizeof(last_error), "%s", e.what());
  } catch (...) {
    std::snprintf(last_error, sizeof(last_error), "%s", "Unknown OpenXLA exception");
  }
  return 1;
}

#define TRY(name, expression) \
  auto name##_result = (expression); \
  if (!name##_result.ok()) return name##_result.status(); \
  auto name = std::move(name##_result).value()
#define CHECK_STATUS(expression) \
  do { auto status = (expression); if (!status.ok()) return status; } while (false)

absl::Status Invalid(const char* message) { return absl::InvalidArgumentError(message); }
absl::Status Active(const BuilderRef& b) {
  return b->built ? Invalid("Builder has already been consumed by Computation.build")
                  : absl::OkStatus();
}
xla::PrimitiveType Type(int dtype) {
  switch (dtype) {
    case OX_F32: return xla::F32;
    case OX_F64: return xla::F64;
    case OX_S32: return xla::S32;
    case OX_S64: return xla::S64;
    default: return xla::PRIMITIVE_TYPE_INVALID;
  }
}
absl::StatusOr<xla::Shape> Shape(const ox_shape& s) {
  if (Type(s.dtype) == xla::PRIMITIVE_TYPE_INVALID) return Invalid("Unsupported element type");
  if (s.rank < 0 || s.rank > OX_MAX_RANK) return Invalid("Invalid tensor rank");
  int64_t elements = 1;
  for (int i = 0; i < s.rank; ++i) {
    if (s.dims[i] < 0) return Invalid("Negative tensor dimension");
    if (s.dims[i] && elements > std::numeric_limits<int64_t>::max() / s.dims[i])
      return Invalid("Tensor dimensions overflow");
    elements *= s.dims[i];
  }
  int width = s.dtype == OX_F64 || s.dtype == OX_S64 ? 8 : 4;
  if (elements > std::numeric_limits<int64_t>::max() / width)
    return Invalid("Tensor byte size overflows");
  return xla::ShapeUtil::MakeShape(Type(s.dtype), {s.dims, static_cast<size_t>(s.rank)});
}
absl::Status ExportShape(const xla::Shape& s, ox_shape* out) {
  if (!s.IsArray() || s.is_dynamic() || s.dimensions().size() > OX_MAX_RANK)
    return Invalid("Only static array shapes of rank at most 16 are supported");
  switch (s.element_type()) {
    case xla::F32: out->dtype = OX_F32; break;
    case xla::F64: out->dtype = OX_F64; break;
    case xla::S32: out->dtype = OX_S32; break;
    case xla::S64: out->dtype = OX_S64; break;
    default: return Invalid("Unsupported element type");
  }
  out->rank = s.dimensions().size();
  for (int i = 0; i < out->rank; ++i) out->dims[i] = s.dimensions(i);
  return absl::OkStatus();
}
absl::Status SaveOp(const BuilderRef& builder, xla::XlaOp value, void** out) {
  TRY(shape, builder->value.GetShape(value));
  ox_shape checked;
  CHECK_STATUS(ExportShape(shape, &checked));
  *out = new Op{builder, value};
  return absl::OkStatus();
}
int OutputCount(const Executable* e) {
  const auto& result = e->shape.result();
  return result.IsTuple() ? result.tuple_shapes_size() : 1;
}

const char* Error() { return last_error; }
void Destroy(int kind, void* handle) {
  switch (kind) {
    case OX_CLIENT: delete static_cast<Client*>(handle); break;
    case OX_BUILDER: delete static_cast<BuilderRef*>(handle); break;
    case OX_OP: delete static_cast<Op*>(handle); break;
    case OX_COMPUTATION: delete static_cast<xla::XlaComputation*>(handle); break;
    case OX_BUFFER: delete static_cast<Buffer*>(handle); break;
    case OX_EXECUTABLE: delete static_cast<Executable*>(handle); break;
  }
}
int ClientCreate(void** out) {
  return Guard([&]() -> absl::Status {
    TRY(client, xla::GetXlaPjrtCpuClient(xla::CpuClientOptions()));
    *out = new Client(std::move(client));
    return absl::OkStatus();
  });
}
int ClientDeviceCount(void* client, int* out) {
  return Guard([&]() -> absl::Status {
    *out = (*static_cast<Client*>(client))->addressable_device_count();
    return absl::OkStatus();
  });
}
int BufferCreate(void* client, const ox_shape* s, const void* data, size_t bytes, void** out) {
  return Guard([&]() -> absl::Status {
    TRY(shape, Shape(*s));
    if (bytes != static_cast<size_t>(xla::ShapeUtil::ByteSizeOf(shape)))
      return Invalid("Host data size does not match its shape");
    const auto& c = *static_cast<Client*>(client);
    if (c->addressable_devices().empty()) return Invalid("Client has no addressable CPU device");
    TRY(memory, c->addressable_devices()[0]->default_memory_space());
    TRY(buffer, c->BufferFromHostBuffer(data, shape.element_type(), shape.dimensions(),
        std::nullopt, xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
        nullptr, memory, nullptr));
    *out = new Buffer{c, std::move(buffer)};
    return absl::OkStatus();
  });
}
int BufferShape(void* buffer, ox_shape* out) {
  return Guard([&]() { return ExportShape(static_cast<Buffer*>(buffer)->value->on_device_shape(), out); });
}
int BufferCopy(void* buffer, void* data, size_t bytes) {
  return Guard([&]() -> absl::Status {
    TRY(literal, static_cast<Buffer*>(buffer)->value->ToLiteralSync());
    auto shape = xla::ShapeUtil::MakeShape(literal->shape().element_type(), literal->shape().dimensions());
    auto row_major = literal->Relayout(shape);
    if (bytes != static_cast<size_t>(row_major.size_bytes())) return Invalid("Output size mismatch");
    if (bytes) std::memcpy(data, row_major.untyped_data(), bytes);
    return absl::OkStatus();
  });
}
int BuilderCreate(const char* name, void** out) {
  return Guard([&]() -> absl::Status {
    *out = new BuilderRef(std::make_shared<Builder>(name));
    return absl::OkStatus();
  });
}
int Parameter(void* builder, int64_t index, const ox_shape* s, const char* name, void** out) {
  return Guard([&]() -> absl::Status {
    const auto& b = *static_cast<BuilderRef*>(builder);
    CHECK_STATUS(Active(b));
    if (index < 0) return Invalid("Negative parameter index");
    TRY(shape, Shape(*s));
    auto status = SaveOp(b, xla::Parameter(&b->value, index, shape, name), out);
    if (status.ok()) {
      ++b->parameter_count;
      if (index > b->max_parameter) b->max_parameter = index;
    }
    return status;
  });
}
int Constant(void* builder, const ox_shape* s, const void* data, size_t bytes, void** out) {
  return Guard([&]() -> absl::Status {
    const auto& b = *static_cast<BuilderRef*>(builder);
    CHECK_STATUS(Active(b));
    TRY(shape, Shape(*s));
    if (bytes != static_cast<size_t>(xla::ShapeUtil::ByteSizeOf(shape))) return Invalid("Constant size mismatch");
    auto literal = xla::Literal::CreateFromShape(shape);
    if (bytes) std::memcpy(literal.untyped_data(), data, bytes);
    return SaveOp(b, xla::ConstantLiteral(&b->value, literal), out);
  });
}
int Binary(int operation, void* lhs, void* rhs, void** out) {
  return Guard([&]() -> absl::Status {
    auto& a = *static_cast<Op*>(lhs);
    auto& b = *static_cast<Op*>(rhs);
    if (a.builder != b.builder) return Invalid("Operands belong to different builders");
    CHECK_STATUS(Active(a.builder));
    xla::XlaOp value;
    switch (operation) {
      case OX_ADD: value = xla::Add(a.value, b.value); break;
      case OX_SUB: value = xla::Sub(a.value, b.value); break;
      case OX_MUL: value = xla::Mul(a.value, b.value); break;
      case OX_DIV: value = xla::Div(a.value, b.value); break;
      case OX_MIN: value = xla::Min(a.value, b.value); break;
      case OX_MAX: value = xla::Max(a.value, b.value); break;
      case OX_DOT: value = xla::Dot(a.value, b.value); break;
      default: return Invalid("Unknown binary operation");
    }
    return SaveOp(a.builder, value, out);
  });
}
int Unary(int operation, void* operand, void** out) {
  return Guard([&]() -> absl::Status {
    auto& a = *static_cast<Op*>(operand);
    CHECK_STATUS(Active(a.builder));
    xla::XlaOp value;
    switch (operation) {
      case OX_NEG: value = xla::Neg(a.value); break;
      case OX_EXP: value = xla::Exp(a.value); break;
      case OX_LOG: value = xla::Log(a.value); break;
      case OX_TANH: value = xla::Tanh(a.value); break;
      case OX_SQRT: value = xla::Sqrt(a.value); break;
      case OX_ABS: value = xla::Abs(a.value); break;
      default: return Invalid("Unknown unary operation");
    }
    return SaveOp(a.builder, value, out);
  });
}
int Reshape(void* operand, int rank, const int64_t* dims, void** out) {
  return Guard([&]() -> absl::Status {
    auto& a = *static_cast<Op*>(operand);
    CHECK_STATUS(Active(a.builder));
    return SaveOp(a.builder, xla::Reshape(a.value, {dims, static_cast<size_t>(rank)}), out);
  });
}
int Transpose(void* operand, int rank, const int64_t* dims, void** out) {
  return Guard([&]() -> absl::Status {
    auto& a = *static_cast<Op*>(operand);
    CHECK_STATUS(Active(a.builder));
    return SaveOp(a.builder, xla::Transpose(a.value, {dims, static_cast<size_t>(rank)}), out);
  });
}
int Broadcast(void* operand, int rank, const int64_t* dims, int count, const int64_t* axes, void** out) {
  return Guard([&]() -> absl::Status {
    auto& a = *static_cast<Op*>(operand);
    CHECK_STATUS(Active(a.builder));
    return SaveOp(a.builder, xla::BroadcastInDim(a.value, {dims, static_cast<size_t>(rank)},
        {axes, static_cast<size_t>(count)}), out);
  });
}
int ReduceSum(void* operand, int count, const int64_t* axes, void** out) {
  return Guard([&]() -> absl::Status {
    auto& a = *static_cast<Op*>(operand);
    CHECK_STATUS(Active(a.builder));
    TRY(shape, a.builder->value.GetShape(a.value));
    auto scalar = xla::ShapeUtil::MakeShape(shape.element_type(), {});
    auto zero = xla::Literal::CreateFromShape(scalar);
    std::memset(zero.untyped_data(), 0, zero.size_bytes());
    xla::XlaBuilder reducer("sum");
    auto left = xla::Parameter(&reducer, 0, scalar, "left");
    auto right = xla::Parameter(&reducer, 1, scalar, "right");
    TRY(computation, reducer.Build(xla::Add(left, right)));
    return SaveOp(a.builder, xla::Reduce(a.value, xla::ConstantLiteral(&a.builder->value, zero),
        computation, {axes, static_cast<size_t>(count)}), out);
  });
}
int Convert(void* operand, int dtype, void** out) {
  return Guard([&]() -> absl::Status {
    auto& a = *static_cast<Op*>(operand);
    CHECK_STATUS(Active(a.builder));
    if (Type(dtype) == xla::PRIMITIVE_TYPE_INVALID) return Invalid("Unsupported element type");
    return SaveOp(a.builder, xla::ConvertElementType(a.value, Type(dtype)), out);
  });
}
int OpShape(void* operand, ox_shape* out) {
  return Guard([&]() -> absl::Status {
    auto& a = *static_cast<Op*>(operand);
    CHECK_STATUS(Active(a.builder));
    TRY(shape, a.builder->value.GetShape(a.value));
    return ExportShape(shape, out);
  });
}
int ComputationBuild(void* const* roots, int count, int tuple, void** out) {
  return Guard([&]() -> absl::Status {
    if (count < 1 || (!tuple && count != 1)) return Invalid("A computation needs at least one root");
    const auto& b = static_cast<Op*>(roots[0])->builder;
    CHECK_STATUS(Active(b));
    if (b->max_parameter != b->parameter_count - 1)
      return Invalid("Parameter indices must be contiguous starting at zero");
    std::vector<xla::XlaOp> values;
    for (int i = 0; i < count; ++i) {
      auto& op = *static_cast<Op*>(roots[i]);
      if (op.builder != b) return Invalid("Roots belong to different builders");
      values.push_back(op.value);
    }
    auto root = tuple ? xla::Tuple(&b->value, values) : values[0];
    TRY(computation, b->value.Build(root));
    b->built = true;
    *out = new xla::XlaComputation(std::move(computation));
    return absl::OkStatus();
  });
}
int Compile(void* client, void* computation, void** out) {
  return Guard([&]() -> absl::Status {
    const auto& c = *static_cast<Client*>(client);
    const auto& computation_value = *static_cast<xla::XlaComputation*>(computation);
    TRY(shape, computation_value.GetProgramShape());
    TRY(executable, c->CompileAndLoad(computation_value, xla::CompileOptions()));
    if (executable->addressable_devices().size() != 1) return Invalid("Only single-device execution is supported");
    *out = new Executable{c, std::move(executable), std::move(shape)};
    return absl::OkStatus();
  });
}
int ExecutableCounts(void* executable, int* inputs, int* outputs) {
  return Guard([&]() -> absl::Status {
    auto* e = static_cast<Executable*>(executable);
    *inputs = e->shape.parameters_size();
    *outputs = OutputCount(e);
    return absl::OkStatus();
  });
}
int ExecutableOutputShape(void* executable, int index, ox_shape* out) {
  return Guard([&]() -> absl::Status {
    auto* e = static_cast<Executable*>(executable);
    if (index < 0 || index >= OutputCount(e)) return Invalid("Output index out of range");
    const auto& result = e->shape.result();
    return ExportShape(result.IsTuple() ? result.tuple_shapes(index) : result, out);
  });
}
int Execute(void* executable, void* const* arguments, int count, void** outputs) {
  return Guard([&]() -> absl::Status {
    auto* e = static_cast<Executable*>(executable);
    if (count != e->shape.parameters_size()) return Invalid("Incorrect number of executable arguments");
    std::vector<std::vector<xla::PjRtBuffer*>> inputs(1);
    xla::ExecuteOptions options;
    options.strict_shape_checking = true;
    for (int i = 0; i < count; ++i) {
      auto* buffer = static_cast<Buffer*>(arguments[i]);
      if (buffer->client != e->client) return Invalid("Buffer belongs to a different client");
      if (!xla::ShapeUtil::Compatible(buffer->value->on_device_shape(), e->shape.parameters(i)))
        return Invalid("Argument element type or dimensions do not match the computation");
      if (buffer->value->device() != e->value->addressable_devices()[0])
        return Invalid("Buffer is on a different device from the executable");
      inputs[0].push_back(buffer->value.get());
      options.non_donatable_input_indices.insert(i);
    }
    TRY(results, e->value->Execute(inputs, options));
    if (results.size() != 1 || results[0].size() != static_cast<size_t>(OutputCount(e)))
      return absl::InternalError("Unexpected number of execution results");
    std::vector<std::unique_ptr<Buffer>> owned;
    for (auto& result : results[0]) {
      CHECK_STATUS(result->GetReadyFuture().Await());
      owned.push_back(std::make_unique<Buffer>(Buffer{e->client, std::move(result)}));
    }
    for (size_t i = 0; i < owned.size(); ++i) outputs[i] = owned[i].release();
    return absl::OkStatus();
  });
}

const ox_api api = {
    sizeof(ox_api), Error, Destroy, ClientCreate, ClientDeviceCount,
    BufferCreate, BufferShape, BufferCopy, BuilderCreate, Parameter, Constant,
    Binary, Unary, Reshape, Transpose, Broadcast, ReduceSum, Convert, OpShape,
    ComputationBuild, Compile, ExecutableCounts, ExecutableOutputShape, Execute};
}  // namespace

extern "C" const ox_api* ocaml_openxla_get_api(int version) {
  return version == OX_ABI_VERSION ? &api : nullptr;
}
