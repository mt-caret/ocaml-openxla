#include <dlfcn.h>
#include <caml/alloc.h>
#include <caml/fail.h>
#include <caml/memory.h>
#include <caml/mlvalues.h>

typedef int (*probe_fn)(float *, char *, size_t);

CAMLprim value caml_openxla_probe(value path) {
  CAMLparam1(path);
  CAMLlocal1(result);
  /* Keep the library loaded until process exit: XLA may own global threads. */
  void *library = dlopen(String_val(path), RTLD_NOW | RTLD_LOCAL);
  if (library == NULL) caml_failwith(dlerror());
  dlerror();
  probe_fn probe = (probe_fn)dlsym(library, "ocaml_xla_probe");
  const char *load_error = dlerror();
  if (load_error != NULL) caml_failwith(load_error);
  float output[3];
  char error[4096] = {0};
  if (probe(output, error, sizeof(error)) != 0) caml_failwith(error);
  result = caml_alloc(3 * Double_wosize, Double_array_tag);
  for (int i = 0; i < 3; ++i) Store_double_field(result, i, output[i]);
  CAMLreturn(result);
}
