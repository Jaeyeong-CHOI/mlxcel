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

//! A SafeTensors file written one tensor at a time, and the directory it goes
//! into.
//!
//! `safetensors::serialize_to_file` cannot report an error from producing a
//! tensor's bytes, and producing them here means reading and decoding a GGUF
//! tensor. The shapes are known up front, so the header is written first and
//! every plane goes to its place as soon as it is ready.

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, ErrorKind, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use safetensors::Dtype;
use safetensors::tensor::{Metadata, TensorInfo};

use crate::error::{GgufError, Result};

/// Name, type and shape of one tensor of the output file.
#[derive(Debug, Clone, PartialEq)]
pub struct Plane {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
}

impl Plane {
    pub fn bytes(&self) -> usize {
        self.shape.iter().product::<usize>() * self.dtype.bitsize() / 8
    }
}

/// An open SafeTensors file with a complete header.
pub struct SafeTensorsWriter {
    file: File,
    path: PathBuf,
    /// Where each tensor not written so far goes: absolute offset and length.
    pending: HashMap<String, (u64, usize)>,
}

impl SafeTensorsWriter {
    /// Create `path` and write the header for `planes`.
    pub fn create(path: PathBuf, mut planes: Vec<Plane>) -> Result<Self> {
        // The order the safetensors crate writes: wide types first, so that
        // every tensor is aligned to its element size.
        planes.sort_by(|a, b| b.dtype.cmp(&a.dtype).then_with(|| a.name.cmp(&b.name)));
        let mut pending = HashMap::with_capacity(planes.len());
        let mut infos = Vec::with_capacity(planes.len());
        let mut end = 0usize;
        for plane in planes {
            let start = end;
            end += plane.bytes();
            pending.insert(plane.name.clone(), (start as u64, end - start));
            infos.push((
                plane.name,
                TensorInfo {
                    dtype: plane.dtype,
                    shape: plane.shape,
                    data_offsets: (start, end),
                },
            ));
        }
        let format = HashMap::from([("format".to_owned(), "mlx".to_owned())]);
        let invalid = |e: String| GgufError::Output(format!("cannot describe the output: {e}"));
        let header = Metadata::new(Some(format), infos).map_err(|e| invalid(e.to_string()))?;
        let mut header = serde_json::to_vec(&header).map_err(|e| invalid(e.to_string()))?;
        header.resize(header.len().next_multiple_of(8), b' ');

        let data_start = 8 + header.len() as u64;
        for (offset, _) in pending.values_mut() {
            *offset += data_start;
        }
        let context = |e| GgufError::io(format!("writing {}", path.display()), e);
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(context)?;
        file.write_all(&(header.len() as u64).to_le_bytes())
            .and_then(|()| file.write_all(&header))
            .map_err(context)?;
        Ok(Self {
            file,
            path,
            pending,
        })
    }

    /// Write one tensor.
    ///
    /// # Panics
    ///
    /// When `name` is not in the header, was written before, or has a length
    /// other than the header says.
    pub fn write(&mut self, name: &str, data: &[u8]) -> Result<()> {
        let (offset, len) = self
            .pending
            .remove(name)
            .unwrap_or_else(|| panic!("tensor '{name}' is not expected"));
        assert_eq!(data.len(), len, "length of tensor '{name}'");
        self.file
            .seek(SeekFrom::Start(offset))
            .and_then(|_| self.file.write_all(data))
            .map_err(|e| GgufError::io(format!("writing {}", self.path.display()), e))
    }

    /// Finish the file.
    ///
    /// # Panics
    ///
    /// When a tensor of the header was never written.
    pub fn finish(self) -> Result<()> {
        assert!(self.pending.is_empty(), "missing {:?}", self.pending.keys());
        self.file
            .sync_all()
            .map_err(|e| GgufError::io(format!("writing {}", self.path.display()), e))
    }
}

/// A directory that only appears under its own name once it is complete.
///
/// Files are written to a sibling directory that is renamed by
/// [`Self::commit`] and deleted when dropped before that.
pub struct StagedDir {
    staging: PathBuf,
    target: PathBuf,
    committed: bool,
}

impl StagedDir {
    /// # Errors
    ///
    /// When `target` exists. That includes an empty directory, because it may
    /// be a mount point, which cannot be replaced.
    ///
    /// Everything that would make [`Self::commit`] fail has to be found here,
    /// before the work is done.
    pub fn create(target: &Path) -> Result<Self> {
        Self::create_with(target, RENAME)
    }

    fn create_with(target: &Path, atomic: Rename) -> Result<Self> {
        let Some(name) = target.file_name() else {
            return Err(unusable(target, "does not name a new directory"));
        };
        let mut staging_name = std::ffi::OsString::from(".");
        staging_name.push(name);
        staging_name.push(format!(".partial-{}", std::process::id()));
        let staging = target.with_file_name(staging_name);
        // `x/.` is the directory `x`, but nothing can be renamed to it.
        let target = target.with_file_name(name);
        // Before the check, because `new/../x` leads nowhere until `new` exists.
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent).map_err(|e| creating(parent, e))?;
        }
        if fs::symlink_metadata(&target).is_ok() {
            return Err(unusable(&target, TAKEN));
        }
        fs::create_dir(&staging).map_err(|e| creating(&staging, e))?;
        let staged = Self {
            staging,
            target,
            committed: false,
        };
        // Exercise the actual operation on the output filesystem before
        // writing weights. Both names stay private and Drop cleans up on error.
        let from = staged.path().join("probe");
        let to = staged.path().join("renamed");
        fs::create_dir(&from)
            .and_then(|()| rename_to_new(&from, &to, atomic))
            .and_then(|()| fs::remove_dir(&to))
            .map_err(|e| creating(&staged.target, e))?;
        Ok(staged)
    }

    pub fn path(&self) -> &Path {
        &self.staging
    }

    /// Move the finished directory to its real name.
    ///
    /// # Errors
    ///
    /// When something has taken the name since [`Self::create`]. It stays as it
    /// is, and the finished directory is deleted.
    pub fn commit(self) -> Result<()> {
        self.commit_with(RENAME)
    }

    fn commit_with(mut self, atomic: Rename) -> Result<()> {
        rename_to_new(&self.staging, &self.target, atomic).map_err(|e| match e.kind() {
            ErrorKind::AlreadyExists => unusable(&self.target, TAKEN),
            _ => creating(&self.target, e),
        })?;
        self.committed = true;
        Ok(())
    }
}

impl Drop for StagedDir {
    fn drop(&mut self) {
        if !self.committed {
            // Best effort: the error that led here is the one to report.
            let _ = fs::remove_dir_all(&self.staging);
        }
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
type Rename = fn(
    rustix::fd::BorrowedFd<'static>,
    std::path::PathBuf,
    rustix::fd::BorrowedFd<'static>,
    std::path::PathBuf,
    rustix::fs::RenameFlags,
) -> rustix::io::Result<()>;
#[cfg(any(target_os = "linux", target_os = "macos"))]
const RENAME: Rename = rustix::fs::renameat_with;

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
type Rename = fn(&Path, &Path) -> io::Result<()>;
#[cfg(windows)]
// MoveFileEx cannot replace a directory.
const RENAME: Rename = |from, to| fs::rename(from, to);
#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
const RENAME: Rename = |_, _| {
    Err(io::Error::new(
        ErrorKind::Unsupported,
        "atomic no-replace rename unavailable",
    ))
};

const TAKEN: &str = "already exists; choose a new directory";

fn unusable(target: &Path, why: &str) -> GgufError {
    GgufError::Output(format!("the output {} {why}", target.display()))
}

fn creating(path: &Path, e: io::Error) -> GgufError {
    GgufError::io(format!("creating {}", path.display()), e)
}

/// Rename a directory to a name that nothing has.
///
/// A plain rename replaces an empty directory, so the system has to check the
/// name and take it in one step.
fn rename_to_new(from: &Path, to: &Path, atomic: Rename) -> io::Result<()> {
    // Fail closed if the kernel or filesystem lacks NOREPLACE.
    // A metadata check followed by rename would race another creator.
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        use rustix::fs::{CWD, RenameFlags};
        atomic(
            CWD,
            from.to_owned(),
            CWD,
            to.to_owned(),
            RenameFlags::NOREPLACE,
        )
        .map_err(io::Error::from)
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        atomic(from, to)
    }
}

#[cfg(test)]
#[path = "writer_tests.rs"]
mod tests;
