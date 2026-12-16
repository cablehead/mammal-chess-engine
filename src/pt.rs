//! Reads Maia-3's checkpoint, `maia3-5m.pt`, as Hugging Face serves it.
//!
//! A PyTorch checkpoint is a zip archive. Its `data.pkl` is a pickle, Python's
//! own format for saved objects, naming each tensor: its storage, offset,
//! shape and strides. Each storage is a file of raw numbers, `data/<key>`.
//! This reads only what `maia3-5m.pt` uses: stored (uncompressed) entries, a
//! protocol 2 pickle of a dict of float32 tensors, little-endian. Anything
//! else is refused with the reason.

use std::collections::HashMap;

/// Each tensor in the checkpoint by name: its shape, its numbers, and the
/// storage they come from (two names on one storage share their numbers).
pub fn tensors(bytes: &[u8]) -> Result<HashMap<String, (Vec<usize>, Vec<f32>, String)>, String> {
    let files = zip_entries(bytes)?;
    let (pkl_name, pkl) = files
        .iter()
        .find(|(n, _)| n.ends_with("/data.pkl"))
        .ok_or("the checkpoint has no data.pkl")?;
    let dir = &pkl_name[..pkl_name.len() - "data.pkl".len()];
    if let Some(order) = files.get(&format!("{dir}byteorder")) {
        if *order != b"little" {
            return Err(format!("the checkpoint is {}-endian", String::from_utf8_lossy(order)));
        }
    }
    let top = match unpickle(pkl)? {
        Value::Dict(d) => d,
        v => return Err(format!("data.pkl holds {v:?}, not a dict of tensors")),
    };
    let mut out = HashMap::new();
    for (k, v) in top {
        let (Value::Str(name), Value::Tensor { key, offset, size, stride }) = (k, v) else {
            return Err("data.pkl holds an entry that is not a named tensor".into());
        };
        let numel: usize = size.iter().product();
        let mut want = vec![1; size.len()];
        for i in (0..size.len().saturating_sub(1)).rev() {
            want[i] = want[i + 1] * size[i + 1];
        }
        if stride != want {
            return Err(format!("{name} is not contiguous"));
        }
        let data = files
            .get(&format!("{dir}data/{key}"))
            .ok_or_else(|| format!("{name}'s storage {key} is missing"))?;
        let raw = data
            .get(offset * 4..(offset + numel) * 4)
            .ok_or_else(|| format!("{name} runs past its storage {key}"))?;
        let v = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        out.insert(name, (size, v, key));
    }
    Ok(out)
}

/// Every entry of a zip archive by name, from its central directory. Only
/// stored entries, as torch writes them, and no zip64.
fn zip_entries(b: &[u8]) -> Result<HashMap<String, &[u8]>, String> {
    let u16_at = |at: usize| b.get(at..at + 2).map(|s| u16::from_le_bytes(s.try_into().unwrap()) as usize);
    let u32_at = |at: usize| b.get(at..at + 4).map(|s| u32::from_le_bytes(s.try_into().unwrap()) as usize);
    let short = || "the checkpoint's zip is cut short".to_string();
    // The end of central directory record: 22 bytes, then a comment of up to
    // 65535 bytes.
    let eocd = (0..=b.len().saturating_sub(22))
        .rev()
        .take(22 + 65535)
        .find(|&i| b[i..i + 4] == [0x50, 0x4b, 0x05, 0x06])
        .ok_or("the checkpoint is not a zip archive")?;
    let count = u16_at(eocd + 10).ok_or_else(short)?;
    let mut at = u32_at(eocd + 16).ok_or_else(short)?;
    if count == 0xffff || at == 0xffff_ffff {
        return Err("the checkpoint is a zip64 archive".into());
    }
    let mut out = HashMap::new();
    for _ in 0..count {
        if b.get(at..at + 4) != Some(&[0x50, 0x4b, 0x01, 0x02]) {
            return Err("the checkpoint's zip directory is broken".into());
        }
        let method = u16_at(at + 10).ok_or_else(short)?;
        let size = u32_at(at + 20).ok_or_else(short)?;
        let (n, e, c) = (
            u16_at(at + 28).ok_or_else(short)?,
            u16_at(at + 30).ok_or_else(short)?,
            u16_at(at + 32).ok_or_else(short)?,
        );
        let local = u32_at(at + 42).ok_or_else(short)?;
        let name = String::from_utf8_lossy(b.get(at + 46..at + 46 + n).ok_or_else(short)?).into_owned();
        if method != 0 {
            return Err(format!("{name} is compressed in the checkpoint"));
        }
        if b.get(local..local + 4) != Some(&[0x50, 0x4b, 0x03, 0x04]) {
            return Err(format!("{name}'s entry in the checkpoint is broken"));
        }
        // The local header has its own extra field: torch pads it to align
        // each storage.
        let start = local + 30 + u16_at(local + 26).ok_or_else(short)? + u16_at(local + 28).ok_or_else(short)?;
        out.insert(name, b.get(start..start + size).ok_or_else(short)?);
        at += 46 + n + e + c;
    }
    Ok(out)
}

#[derive(Clone, Debug)]
enum Value {
    Mark,
    Int(i64),
    Bool,
    Str(String),
    Tuple(Vec<Value>),
    Dict(Vec<(Value, Value)>),
    Global(String),
    Storage { key: String },
    Tensor { key: String, offset: usize, size: Vec<usize>, stride: Vec<usize> },
}

/// Runs the pickle's opcodes on a stack, for the ones a checkpoint of float32
/// tensors uses. The only calls it makes are the two that build its objects:
/// torch's tensor rebuild, and an empty OrderedDict for its hooks.
fn unpickle(p: &[u8]) -> Result<Value, String> {
    let mut stack: Vec<Value> = vec![];
    let mut memo: HashMap<usize, Value> = HashMap::new();
    let mut i = 0;
    let take = |i: &mut usize, n: usize| -> Result<&[u8], String> {
        let s = p.get(*i..*i + n).ok_or("data.pkl is cut short")?;
        *i += n;
        Ok(s)
    };
    let pop = |stack: &mut Vec<Value>| stack.pop().ok_or_else(|| "data.pkl pops an empty stack".to_string());
    let to_mark = |stack: &mut Vec<Value>| -> Result<Vec<Value>, String> {
        let m = stack
            .iter()
            .rposition(|v| matches!(v, Value::Mark))
            .ok_or("data.pkl has no mark")?;
        let items = stack.split_off(m + 1);
        stack.pop();
        Ok(items)
    };
    let int = |v: &Value| match v {
        Value::Int(n) if *n >= 0 => Ok(*n as usize),
        v => Err(format!("data.pkl has {v:?} where a size belongs")),
    };
    let ints = |v: &Value| match v {
        Value::Tuple(t) => t.iter().map(int).collect::<Result<Vec<_>, _>>(),
        v => Err(format!("data.pkl has {v:?} where a shape belongs")),
    };
    loop {
        let op = *take(&mut i, 1)?.first().unwrap();
        match op {
            0x80 => {
                let v = take(&mut i, 1)?[0];
                if v > 2 {
                    return Err(format!("data.pkl is pickle protocol {v}, not 2"));
                }
            }
            b'}' => stack.push(Value::Dict(vec![])),
            b'(' => stack.push(Value::Mark),
            b'X' => {
                let n = u32::from_le_bytes(take(&mut i, 4)?.try_into().unwrap()) as usize;
                let s = std::str::from_utf8(take(&mut i, n)?).map_err(|e| e.to_string())?;
                stack.push(Value::Str(s.to_string()));
            }
            b'c' => {
                let line = |i: &mut usize| -> Result<String, String> {
                    let end = p[*i..].iter().position(|&c| c == b'\n').ok_or("data.pkl is cut short")?;
                    let s = String::from_utf8_lossy(&p[*i..*i + end]).into_owned();
                    *i += end + 1;
                    Ok(s)
                };
                let (module, name) = (line(&mut i)?, line(&mut i)?);
                stack.push(Value::Global(format!("{module} {name}")));
            }
            b'J' => stack.push(Value::Int(i32::from_le_bytes(take(&mut i, 4)?.try_into().unwrap()) as i64)),
            b'K' => stack.push(Value::Int(take(&mut i, 1)?[0] as i64)),
            b'M' => stack.push(Value::Int(u16::from_le_bytes(take(&mut i, 2)?.try_into().unwrap()) as i64)),
            // A tensor's requires_grad: unused here.
            0x88 | 0x89 => stack.push(Value::Bool),
            b')' => stack.push(Value::Tuple(vec![])),
            0x85..=0x87 => {
                let n = (op - 0x84) as usize;
                if stack.len() < n {
                    return Err("data.pkl pops an empty stack".into());
                }
                let t = stack.split_off(stack.len() - n);
                stack.push(Value::Tuple(t));
            }
            b't' => {
                let t = to_mark(&mut stack)?;
                stack.push(Value::Tuple(t));
            }
            b'q' => {
                let k = take(&mut i, 1)?[0] as usize;
                memo.insert(k, stack.last().ok_or("data.pkl memoizes nothing")?.clone());
            }
            b'r' => {
                let k = u32::from_le_bytes(take(&mut i, 4)?.try_into().unwrap()) as usize;
                memo.insert(k, stack.last().ok_or("data.pkl memoizes nothing")?.clone());
            }
            b'h' | b'j' => {
                let k = if op == b'h' {
                    take(&mut i, 1)?[0] as usize
                } else {
                    u32::from_le_bytes(take(&mut i, 4)?.try_into().unwrap()) as usize
                };
                stack.push(memo.get(&k).ok_or_else(|| format!("data.pkl gets memo {k}, never put"))?.clone());
            }
            b'Q' => {
                // A persistent id: ('storage', torch.FloatStorage, key, location, size).
                match pop(&mut stack)? {
                    Value::Tuple(t) if t.len() == 5 && matches!(&t[0], Value::Str(s) if s == "storage") => {
                        match (&t[1], &t[2]) {
                            (Value::Global(g), Value::Str(key)) if g == "torch FloatStorage" => {
                                stack.push(Value::Storage { key: key.clone() })
                            }
                            (Value::Global(g), _) => return Err(format!("data.pkl has a {g}, not float32")),
                            _ => return Err("data.pkl has a storage with no key".into()),
                        }
                    }
                    v => return Err(format!("data.pkl has a persistent id {v:?}")),
                }
            }
            b'R' => {
                let args = pop(&mut stack)?;
                let f = pop(&mut stack)?;
                let v = match (&f, &args) {
                    (Value::Global(g), Value::Tuple(a)) if g == "collections OrderedDict" && a.is_empty() => {
                        Value::Dict(vec![])
                    }
                    (Value::Global(g), Value::Tuple(a)) if g == "torch._utils _rebuild_tensor_v2" && a.len() == 6 => {
                        let Value::Storage { key } = &a[0] else {
                            return Err("data.pkl rebuilds a tensor from no storage".into());
                        };
                        Value::Tensor { key: key.clone(), offset: int(&a[1])?, size: ints(&a[2])?, stride: ints(&a[3])? }
                    }
                    _ => return Err(format!("data.pkl calls {f:?}, which this reader does not")),
                };
                stack.push(v);
            }
            b'u' => {
                let items = to_mark(&mut stack)?;
                if items.len() % 2 != 0 {
                    return Err("data.pkl sets a key with no value".into());
                }
                let Some(Value::Dict(d)) = stack.last_mut() else {
                    return Err("data.pkl sets items on something that is not a dict".into());
                };
                let mut it = items.into_iter();
                while let (Some(k), Some(v)) = (it.next(), it.next()) {
                    d.push((k, v));
                }
            }
            b'.' => return pop(&mut stack),
            op => return Err(format!("data.pkl uses pickle opcode {op:#04x}, which this reader does not")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refuses_what_it_does_not_read() {
        assert!(tensors(b"not a zip").unwrap_err().contains("not a zip"));
        assert!(unpickle(b"\x80\x04.").unwrap_err().contains("protocol 4"));
        assert!(unpickle(b"\x80\x02]").unwrap_err().contains("0x5d"));
        assert!(unpickle(b"\x80\x02cos\nsystem\n)R.").unwrap_err().contains("os system"));
    }

    #[test]
    fn reads_maia3_5m() {
        let t = tensors(include_bytes!("../maia3-5m.pt")).unwrap();
        assert_eq!(t.len(), 156);
        assert_eq!(t["smolgen_shared_weight"].0, vec![64 * 64, 64]);
        assert_eq!(t["fc_value.weight"].0, vec![3, 256]);
    }
}
