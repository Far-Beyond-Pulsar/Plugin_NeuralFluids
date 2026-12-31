//! Case dump per DESIGN.md: `NFPC`, u32 version 1, nx, ny, nz, label u32, bx, by, bz, D, q_prev, q_ref.
use crate::case::Case;
use std::io::{self, Read, Write};

fn w_f32<W: Write>(w: &mut W, v: &[f32]) -> io::Result<()> {
    w.write_all(bytemuck::cast_slice(v))
}
fn r_vec<R: Read, T: bytemuck::Pod + Default + Clone>(r: &mut R, n: usize) -> io::Result<Vec<T>> {
    let mut v = vec![T::default(); n];
    r.read_exact(bytemuck::cast_slice_mut(&mut v))?;
    Ok(v)
}

pub fn write_case<W: Write>(w: &mut W, c: &Case) -> io::Result<()> {
    w.write_all(b"NFPC")?;
    w.write_all(&1u32.to_le_bytes())?;
    for d in c.dims {
        w.write_all(&(d as u32).to_le_bytes())?;
    }
    w.write_all(bytemuck::cast_slice(&c.label))?;
    for a in [&c.bx, &c.by, &c.bz, &c.d, &c.q_prev, &c.q_ref] {
        w_f32(w, a)?;
    }
    Ok(())
}

pub fn read_case<R: Read>(r: &mut R) -> io::Result<Case> {
    let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m.to_string());
    let mut hdr = [0u8; 20];
    r.read_exact(&mut hdr)?;
    if &hdr[0..4] != b"NFPC" {
        return Err(bad("bad magic"));
    }
    let u = |i: usize| u32::from_le_bytes(hdr[i..i + 4].try_into().unwrap());
    if u(4) != 1 {
        return Err(bad("unsupported version"));
    }
    let dims = [u(8) as usize, u(12) as usize, u(16) as usize];
    let [nx, ny, nz] = dims;
    let n = nx * ny * nz;
    Ok(Case {
        dims,
        label: r_vec(r, n)?,
        bx: r_vec(r, (nx + 1) * ny * nz)?,
        by: r_vec(r, nx * (ny + 1) * nz)?,
        bz: r_vec(r, nx * ny * (nz + 1))?,
        d: r_vec(r, n)?,
        q_prev: r_vec(r, n)?,
        q_ref: r_vec(r, n)?,
    })
}

// A real path from a headless tool, never a project file (Pulsar: architecture/std-fs-allowed.txt).
#[expect(clippy::disallowed_methods)]
pub fn write_cases(path: &std::path::Path, cases: &[Case]) -> io::Result<()> {
    let mut w = io::BufWriter::new(std::fs::File::create(path)?);
    for c in cases {
        write_case(&mut w, c)?;
    }
    w.flush()
}

// A real path from a headless tool, never a project file (Pulsar: architecture/std-fs-allowed.txt).
#[expect(clippy::disallowed_methods)]
pub fn read_cases(path: &std::path::Path) -> io::Result<Vec<Case>> {
    let mut r = io::BufReader::new(std::fs::File::open(path)?);
    let mut v = Vec::new();
    loop {
        match read_case(&mut r) {
            Ok(c) => v.push(c),
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e),
        }
    }
    Ok(v)
}
