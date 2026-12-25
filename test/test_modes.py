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

        owner = "let f c host = let b = Buffer.of_bigarray c host in "
        compile_case(owner + "let other = Buffer.retain (borrow_ b) in "
                     "ignore (Buffer.shape (borrow_ b)); Buffer.release b; Buffer.release other")
        compile_case(owner + "Buffer.release b; Buffer.shape b", "unique")
        compile_case(owner + "Buffer.release b; Buffer.release b", "unique")
        compile_case(owner + "ignore (Buffer.shape b); Buffer.release b", "unique")
        compile_case(owner + "let alias = b in Buffer.release b; Buffer.shape alias", "unique")
        compile_case(owner + "Buffer.release (borrow_ b)", "unique")
        compile_case(owner + "let x = borrow_ b in Buffer.release b; Buffer.shape x", "being borrowed")
        compile_case(owner + "Buffer.with_release b (fun x -> Buffer.release x)", "unique")
        compile_case(owner + "Buffer.with_release b (fun x -> x)", "local")
        compile_case(owner + "Buffer.with_release b (fun _ -> ()); Buffer.shape b", "unique")

        prelude = ("let f c host = Buffer.with_scope (fun s -> "
                   "let b = Buffer.of_bigarray_in s c host in ")
        compile_case(prelude + "Buffer.retain b [@nontail])")
        compile_case(prelude + "Buffer.release b [@nontail])", "unique")
        compile_case(prelude + "b)", "local")
        compile_case(prelude + "(fun () -> Buffer.shape b))", "local")
        compile_case("let f e = Buffer.with_scope (fun s -> "
                     "let ys = Executable.run_in s e [::] in Iarray.get ys 0)", "local")
        compile_case("let f e = Buffer.release (Executable.run e [||]).(0)", "unique")
        outputs = "let f e = match Executable.run_owned e [::] with | [y] -> "
        compile_case(outputs + "Buffer.release y | _ -> ()")
        compile_case(outputs + "Buffer.release y; Buffer.release y | _ -> ()", "unique")
        mapped = "let f e = Executable.run_map e ~inputs:(fun _ -> [::]) ~f:(fun _ b -> "
        compile_case(mapped + "Buffer.shape b [@nontail])")
        compile_case(mapped + "b)", "local")
        compile_case(mapped + "Buffer.release b)", "unique")
        compile_case("let f (b : Builder.t) = "
                     "Domain.Safe.spawn (fun () -> ignore (Op.scalar_f32 b 1.))", "portable")
        compile_case("let f (x : Op.t) = "
                     "Domain.Safe.spawn (fun () -> ignore (Op.shape x))", "portable")


if __name__ == "__main__":
    check(sys.argv[1], Path(sys.argv[2]).resolve())
