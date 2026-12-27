//! Stage the next expert window on the host while the previous copy is submitted.
//! The device still has a single queue and a single outstanding transfer here.
use super::{Arc, BudgetExceeded, Buffer, Commands, Context, Device, Result, Tensor, ensure, vk};

pub(super) fn enabled(value: Option<&str>) -> bool {
    value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on"))
}

fn slot_size(payload: usize, window: usize, free: usize, destinations: usize) -> Option<usize> {
    // Never take a slot needed by a destination or split a single-window upload.
    if payload <= window || window < 8192 || window % 8 != 0 || free < destinations.checked_add(2)? {
        return None;
    }
    Some(window / 2)
}

/// Separate allocations are required. A write to non-coherent memory can
/// flush the entire mapping, including the other half of a shared buffer.
pub(super) fn pair(
    device: &Arc<Device>,
    payload: usize,
    window: usize,
    destinations: usize,
) -> Result<Option<[Arc<Buffer>; 2]>> {
    let Some(size) = slot_size(payload, window, device.available_allocation_slots(), destinations)
    else {
        return Ok(None);
    };
    let req = device.buffer_requirements(size, true)?;
    // Each slot must fit in its own half, including driver padding. Device::host
    // rechecks the live per-heap budget and slot count on both allocations.
    if req.host_bytes.max(req.gpu_bytes) > size as u64 {
        return Ok(None);
    }
    let allocate = || -> Result<_> { Ok([device.host(size)?, device.host(size)?]) };
    match allocate() {
        Ok(slots) => Ok(Some(slots)),
        Err(error) if error.is::<BudgetExceeded>() => Ok(None),
        Err(error) => Err(error),
    }
}

#[derive(Default)]
struct Window {
    matrix: usize,
    offset: usize,
    payload: usize,
    copies: Vec<(vk::Buffer, vk::BufferCopy)>,
}

impl Window {
    fn fill(
        &mut self,
        slot: &Buffer,
        tensors: &[Tensor<'_>],
        pending: &[(usize, Arc<Buffer>)],
    ) -> Result<()> {
        self.copies.clear();
        let mut used = 0usize;
        let capacity = slot.size as usize;
        while self.matrix < pending.len() && used < capacity {
            let (index, destination) = &pending[self.matrix];
            let data = tensors[*index].bytes();
            let count = (data.len() - self.offset).min(capacity - used);
            ensure!(count > 0, "empty packed matrix in upload window");
            let padded = count.next_multiple_of(4);
            ensure!(
                self.offset.checked_add(padded).is_some_and(|n| n as u64 <= destination.size),
                "expert upload exceeds destination"
            );
            slot.write(used, &data[self.offset..self.offset + count])?;
            if padded > count {
                slot.write(used + count, &[0; 3][..padded - count])?;
            }
            self.copies.push((destination.raw, vk::BufferCopy {
                src_offset: used as u64,
                dst_offset: self.offset as u64,
                size: padded as u64,
            }));
            self.payload = self.payload.checked_add(count).context("expert upload size overflow")?;
            used += padded;
            self.offset += count;
            if self.offset == data.len() {
                self.matrix += 1;
                self.offset = 0;
            }
        }
        Ok(())
    }
}

pub(super) fn upload(
    device: &Arc<Device>,
    slots: &[Arc<Buffer>; 2],
    tensors: &[Tensor<'_>],
    pending: &[(usize, Arc<Buffer>)],
    host_work: impl FnOnce() -> Result<()>,
) -> Result<(usize, u64)> {
    let mut window = Window::default();
    let mut current = 0;
    let mut submissions = 0u64;
    let mut commands = Commands::new(Arc::clone(device), 1)?;
    window.fill(&slots[current], tensors, pending)?;
    loop {
        commands.begin()?;
        for (destination, region) in &window.copies {
            // SAFETY: fill checks mapped and destination sizes. Each non-final
            // piece ends at a word boundary. Both slots and every destination
            // are leased until the fence joins, including callback failures.
            unsafe {
                device.raw.cmd_copy_buffer(
                    commands.raw,
                    slots[current].raw,
                    *destination,
                    std::slice::from_ref(region),
                );
            }
        }
        commands.transfer_to_compute();
        submissions += 1;
        if window.matrix == pending.len() {
            commands.submit_with_host_work(host_work)?;
            return Ok((window.payload, submissions));
        }
        current ^= 1;
        // vkCmdCopyBuffer copied the regions into the command buffer. Only
        // metadata and the alternate mapped allocation are rewritten here.
        commands.submit_with_host_work(|| window.fill(&slots[current], tensors, pending))?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pipeline_requires_opt_in_and_two_bounded_windows() {
        for value in [None, Some("0"), Some("off"), Some("unexpected")] {
            assert!(!enabled(value));
        }
        assert!(enabled(Some(" On ")));
        assert_eq!(slot_size(8192, 8192, 5, 3), None);
        assert_eq!(slot_size(8193, 8192, 4, 3), None);
        assert_eq!(slot_size(8193, 4096, 5, 3), None);
        assert_eq!(slot_size(10000, 8196, 5, 3), None);
        assert_eq!(slot_size(8193, 8192, 5, 3), Some(4096));
        assert_eq!(slot_size(8193, 8192, usize::MAX, usize::MAX), None);
    }
}
