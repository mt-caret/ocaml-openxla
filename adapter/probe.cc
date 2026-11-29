#include <cstdio>
#include <exception>
#include <vector>

#include "absl/status/status.h"
#include "xla/hlo/builder/lib/constants.h"
#include "xla/hlo/builder/xla_builder.h"
#include "xla/literal.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/pjrt/plugin/xla_cpu/cpu_client_options.h"
#include "xla/pjrt/plugin/xla_cpu/xla_cpu_pjrt_client.h"

namespace {
absl::Status Run(float* output) {
  auto client = xla::GetXlaPjrtCpuClient(xla::CpuClientOptions());
  if (!client.ok()) return client.status();
  xla::XlaBuilder builder("ocaml_xla_build_probe");
  auto a = xla::ConstantR1<float>(&builder, {1.0f, 2.0f, 3.0f});
  auto b = xla::ConstantR1<float>(&builder, {4.0f, 5.0f, 6.0f});
  auto computation = builder.Build(xla::Add(a, b));
  if (!computation.ok()) return computation.status();
  auto executable = (*client)->CompileAndLoad(*computation, xla::CompileOptions());
  if (!executable.ok()) return executable.status();
  std::vector<std::vector<xla::PjRtBuffer*>> inputs(1);
  auto results = (*executable)->Execute(inputs, xla::ExecuteOptions());
  if (!results.ok()) return results.status();
  if (results->size() != 1 || (*results)[0].size() != 1)
    return absl::InternalError("Expected one device and one output");
  auto literal = (*results)[0][0]->ToLiteralSync();
  if (!literal.ok()) return literal.status();
  for (int i = 0; i < 3; ++i) output[i] = (*literal)->data<float>()[i];
  return absl::OkStatus();
}
}  // namespace

// Caller supplies three floats and an error buffer. No C++ ownership crosses
// this boundary, and all execution completes before returning to the caller.
extern "C" int ocaml_xla_probe(float* output, char* error, size_t error_size) {
  try {
    auto status = Run(output);
    if (status.ok()) return 0;
    std::snprintf(error, error_size, "%s", status.ToString().c_str());
  } catch (const std::exception& e) {
    std::snprintf(error, error_size, "%s", e.what());
  } catch (...) {
    std::snprintf(error, error_size, "Unknown C++ exception");
  }
  return 1;
}
