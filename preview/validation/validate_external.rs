// Test-only driver. A preflight never claims that tensors were converted.
use mlxcel_gguf::{ConvertOptions, GgufError, convert};
use std::{env, fs, path::PathBuf, process::ExitCode};

fn main() -> ExitCode {
    std::panic::set_hook(Box::new(|_| eprintln!("panic")));
    let args: Vec<_> = env::args_os().skip(1).collect();
    if args.iter().take(3).any(|arg| arg == "--preflight") {
        return ExitCode::from(2);
    }
    let preflight = match args.as_slice() {
        [_, _, _] => false,
        [_, _, _, flag] if flag == "--preflight" => true,
        _ => return ExitCode::from(2),
    };
    let input = PathBuf::from(&args[0]);
    let tokenizer = PathBuf::from(&args[1]);
    let output = PathBuf::from(&args[2]);
    if preflight
        && (!fs::symlink_metadata(&output).is_ok_and(|m| m.is_dir())
            || !matches!(
                fs::read_dir(&output).ok().and_then(|mut d| d.next()),
                Some(Ok(_))
            ))
    {
        return ExitCode::from(2);
    }
    let original = fs::read(tokenizer.join("tokenizer.json"));
    let options = ConvertOptions {
        input,
        output,
        tokenizer: Some(tokenizer),
    };
    let mut writes = 0;
    let error = match convert(&options, |_, _| writes += 1) {
        Ok(_)
            if !preflight
                && writes > 0
                && original.as_ref().is_ok_and(|bytes| {
                    fs::read(options.output.join("tokenizer.json")).is_ok_and(|s| s == *bytes)
                }) =>
        {
            println!("CONVERTED");
            return ExitCode::SUCCESS;
        }
        Ok(_) => "unexpected success or changed tokenizer",
        Err(GgufError::Output(msg))
            if preflight
                && writes == 0
                && original.is_ok()
                && msg
                    == format!(
                        "the output {} already exists; choose a new directory",
                        options.output.display()
                    ) =>
        {
            println!("PREFLIGHT_ONLY");
            return ExitCode::SUCCESS;
        }
        Err(GgufError::Unsupported(_)) => "unsupported",
        Err(GgufError::Output(_)) => "output",
        Err(GgufError::Malformed(_)) => "malformed",
        Err(GgufError::Io { .. }) => "io",
    };
    eprintln!("{error}");
    ExitCode::FAILURE
}
