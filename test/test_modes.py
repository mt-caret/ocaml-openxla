"""Type-check the public interface without relying on Dune's private CMI paths."""
from pathlib import Path
import subprocess
import sys
import tempfile


def check(compiler, interface):
    with tempfile.TemporaryDirectory() as work:
        source = Path(work) / "borrow.ml"
        subprocess.run([compiler, "-c", "-o", "openxla.cmi", interface],
                       cwd=work, check=True)

        def compile_case(program, error=None):
            source.write_text("open Openxla\n" + program + "\n")
            run = subprocess.run([compiler, "-stop-after", "typing", source.name],
                                 cwd=work, capture_output=True, text=True)
            if not error and run.returncode:
                raise AssertionError(run.stderr)
            if error and (not run.returncode or error not in run.stderr):
                raise AssertionError(f"Expected {error!r} for {program}\n{run.stderr}")

        prelude = ("let f c host = Buffer.with_scope (fun s -> "
                   "let b = Buffer.of_bigarray_in s c host in ")
        compile_case(prelude + "Buffer.retain b [@nontail])")
        compile_case(prelude + "b)", "local")
        compile_case(prelude + "(fun () -> Buffer.shape b))", "local")
        compile_case("let f e = Buffer.with_scope (fun s -> "
                     "let ys = Executable.run_in s e [::] in Iarray.get ys 0)", "local")
        compile_case("let f (b : Builder.t) = "
                     "Domain.Safe.spawn (fun () -> ignore (Op.scalar_f32 b 1.))", "portable")
        compile_case("let f (x : Op.t) = "
                     "Domain.Safe.spawn (fun () -> ignore (Op.shape x))", "portable")


if __name__ == "__main__":
    check(sys.argv[1], Path(sys.argv[2]).resolve())
