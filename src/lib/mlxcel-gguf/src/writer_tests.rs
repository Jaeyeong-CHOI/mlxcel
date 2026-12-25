// Copyright 2025-2026 Lablup Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use safetensors::SafeTensors;

use super::*;

fn plane(name: &str, dtype: Dtype, shape: &[usize]) -> Plane {
    Plane {
        name: name.to_owned(),
        dtype,
        shape: shape.to_vec(),
    }
}

#[test]
fn writes_a_file_the_safetensors_crate_reads() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.safetensors");
    let planes = vec![
        plane("b.scales", Dtype::F16, &[3, 1]),
        plane("a.norm", Dtype::F16, &[5]),
        plane("b.weight", Dtype::U32, &[3, 2]),
    ];
    let mut writer = SafeTensorsWriter::create(path.clone(), planes).unwrap();
    // Any order.
    writer.write("a.norm", &[9; 10]).unwrap();
    writer.write("b.weight", &[7; 24]).unwrap();
    writer.write("b.scales", &[8; 6]).unwrap();
    writer.finish().unwrap();

    let bytes = fs::read(&path).unwrap();
    let (_, metadata) = SafeTensors::read_metadata(&bytes).unwrap();
    assert_eq!(metadata.metadata().as_ref().unwrap()["format"], "mlx");
    let tensors = SafeTensors::deserialize(&bytes).unwrap();
    assert_eq!(tensors.len(), 3);
    for (name, dtype, shape, data) in [
        ("a.norm", Dtype::F16, vec![5], vec![9u8; 10]),
        ("b.weight", Dtype::U32, vec![3, 2], vec![7; 24]),
        ("b.scales", Dtype::F16, vec![3, 1], vec![8; 6]),
    ] {
        let t = tensors.tensor(name).unwrap();
        assert_eq!(
            (t.dtype(), t.shape(), t.data()),
            (dtype, &shape[..], &data[..])
        );
        let offset = t.data().as_ptr() as usize - bytes.as_ptr() as usize;
        assert_eq!(offset % (dtype.bitsize() / 8), 0, "{name} is aligned");
    }
}

#[test]
#[should_panic(expected = "missing [\"b\"]")]
fn a_forgotten_tensor_does_not_go_unnoticed() {
    let dir = tempfile::tempdir().unwrap();
    let planes = ["a", "b"].map(|name| plane(name, Dtype::F16, &[1]));
    let path = dir.path().join("model.safetensors");
    let mut writer = SafeTensorsWriter::create(path, planes.to_vec()).unwrap();
    writer.write("a", &[0; 2]).unwrap();
    let _ = writer.finish();
}

#[test]
fn never_replaces_a_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.safetensors");
    fs::write(&path, b"keep").unwrap();
    assert!(SafeTensorsWriter::create(path.clone(), Vec::new()).is_err());
    assert_eq!(fs::read(&path).unwrap(), b"keep");
}

fn entries(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    names
}

#[test]
fn the_directory_appears_complete_or_not_at_all() {
    let root = tempfile::tempdir().unwrap();
    let target = root.path().join("new").join("model");

    let staged = StagedDir::create(&target).unwrap();
    fs::write(staged.path().join("config.json"), b"{}").unwrap();
    assert!(!target.exists());
    drop(staged);
    assert!(entries(&root.path().join("new")).is_empty(), "cleaned up");

    let staged = StagedDir::create(&target).unwrap();
    fs::write(staged.path().join("config.json"), b"{}").unwrap();
    staged.commit().unwrap();
    assert_eq!(entries(&root.path().join("new")), ["model"]);
    assert_eq!(entries(&target), ["config.json"]);

    // `other/.` is just another way to write `other`.
    for (spelling, name) in [("other/.", "other"), ("third/", "third")] {
        let staged = StagedDir::create(&root.path().join(spelling)).unwrap();
        staged.commit().unwrap();
        assert!(root.path().join(name).is_dir(), "{spelling}");
    }
}

/// Even an empty directory: it can be a mount point, and the conversion would
/// only find out at the very end that it cannot be replaced.
#[test]
fn refuses_a_target_that_exists() {
    let root = tempfile::tempdir().unwrap();
    let used = root.path().join("used");
    fs::create_dir(&used).unwrap();
    fs::write(used.join("notes.txt"), b"mine").unwrap();
    let empty = root.path().join("empty");
    fs::create_dir(&empty).unwrap();
    let file = root.path().join("file");
    fs::write(&file, b"mine").unwrap();
    for (target, reason) in [
        (used, "already exists"),
        (empty, "already exists"),
        (file, "already exists"),
        (root.path().join("used/."), "already exists"),
        (root.path().join(".."), "does not name a new directory"),
        (root.path().join("new/.."), "does not name a new directory"),
    ] {
        let error = StagedDir::create(&target).err().expect("must be refused");
        assert!(error.to_string().contains(reason), "{error}");
    }
    assert_eq!(
        entries(root.path()),
        ["empty", "file", "used"],
        "nothing is left behind"
    );

    // The system cannot look this up before `new` exists.
    let error = StagedDir::create(&root.path().join("new/../used")).err();
    assert!(error.unwrap().to_string().contains("already exists"));
    let error = StagedDir::create(&root.path().join("file/model")).err();
    assert!(error.unwrap().to_string().contains("creating"));
}

/// A directory that fills up while the conversion runs must survive the commit.
#[test]
fn commit_does_not_replace_files_that_appeared_meanwhile() {
    let root = tempfile::tempdir().unwrap();
    let target = root.path().join("model");
    let staged = StagedDir::create(&target).unwrap();
    fs::create_dir(&target).unwrap();
    fs::write(target.join("mine"), b"mine").unwrap();
    assert!(staged.commit().is_err());
    assert_eq!(entries(&target), ["mine"]);
    assert_eq!(entries(root.path()), ["model"], "the staging copy is gone");
}

/// A plain rename would put the checkpoint in the place of an empty directory.
#[test]
fn commit_does_not_replace_an_empty_directory_that_appeared_meanwhile() {
    let root = tempfile::tempdir().unwrap();
    let target = root.path().join("model");
    let staged = StagedDir::create(&target).unwrap();
    fs::write(staged.path().join("config.json"), b"{}").unwrap();
    fs::create_dir(&target).unwrap();
    let error = staged.commit().unwrap_err();
    assert!(error.to_string().contains("already exists"), "{error}");
    assert!(entries(&target).is_empty());
    assert_eq!(entries(root.path()), ["model"], "the staging copy is gone");
}

#[test]
fn concurrent_publishers_leave_exactly_one_checkpoint() {
    let root = tempfile::tempdir().unwrap();
    let target = root.path().join("model");
    let first = StagedDir::create(&target).unwrap();
    // Distinct staging paths model different process IDs.
    let mut second = StagedDir::create(&root.path().join("other")).unwrap();
    second.target = target.clone();
    fs::write(first.path().join("first"), b"{}").unwrap();
    fs::write(second.path().join("second"), b"{}").unwrap();
    std::thread::scope(|scope| {
        let a = scope.spawn(|| first.commit().is_ok());
        let b = second.commit().is_ok();
        assert_ne!(a.join().unwrap(), b);
        assert_eq!(entries(&target), [if b { "second" } else { "first" }]);
    });
    assert_eq!(entries(root.path()), ["model"]);
}

#[cfg(unix)]
#[test]
fn refuses_a_symlink_as_target() {
    let root = tempfile::tempdir().unwrap();
    let real = root.path().join("real");
    fs::create_dir(&real).unwrap();
    let link = root.path().join("link");
    std::os::unix::fs::symlink(&real, &link).unwrap();
    assert!(StagedDir::create(&link).is_err());
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
const UNSUPPORTED: Rename = |_, _, _, _, flags| {
    assert_eq!(flags, rustix::fs::RenameFlags::NOREPLACE);
    Err(rustix::io::Errno::OPNOTSUPP)
};
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
const UNSUPPORTED: Rename = |_, _| Err(ErrorKind::Unsupported.into());

#[test]
fn unsupported_rename_fails_before_writing_weights() {
    let root = tempfile::tempdir().unwrap();
    let target = root.path().join("out");
    assert!(StagedDir::create_with(&target, UNSUPPORTED).is_err());
    assert_eq!(fs::read_dir(root.path()).unwrap().count(), 0);
}

#[test]
fn unsupported_rename_at_commit_never_falls_back() {
    let root = tempfile::tempdir().unwrap();
    let target = root.path().join("out");
    let staged = StagedDir::create(&target).unwrap();
    fs::write(staged.path().join("weights"), b"data").unwrap();
    // The target is free: a fallback to ordinary rename would succeed.
    let error = staged.commit_with(UNSUPPORTED).unwrap_err();
    let GgufError::Io { source, .. } = error else {
        panic!("expected a filesystem error: {error}");
    };
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    assert_eq!(
        source.raw_os_error(),
        Some(rustix::io::Errno::OPNOTSUPP.raw_os_error())
    );
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    assert_eq!(source.kind(), ErrorKind::Unsupported);
    assert_eq!(fs::read_dir(root.path()).unwrap().count(), 0);
}
