//! Shared No-API lowering for the DXIL and tokenized DXBC compute frontends.

use std::collections::BTreeMap;

use crate::dxil::{DxilError, RawBuffer, RootBuffer};
use crate::ssa::{SsaModule, SsaOp, Ty, ValueId};

mod bitcode;
mod llvm;
mod tokenized;

pub(crate) use bitcode::disassemble_bitcode;
pub(crate) use llvm::{compile_graphics, compile_ir};
pub(crate) use tokenized::compile_tokens;

struct Lowering {
    module: SsaModule,
    current_block: usize,
    addresses: BTreeMap<RawBuffer, ValueId>,
    bindings: BTreeMap<RawBuffer, u8>,
}

impl Lowering {
    fn new(group: [u32; 3], bindings: &[RootBuffer]) -> Result<Self, DxilError> {
        if group.contains(&0)
            || group[2] > 64
            || group
                .into_iter()
                .try_fold(1u32, u32::checked_mul)
                .is_none_or(|size| size > 1024)
        {
            return Err(DxilError::InvalidProgram("invalid compute workgroup size"));
        }
        let mut map = BTreeMap::new();
        let mut used = [false; 32];
        for &RootBuffer { resource, sgpr } in bindings {
            if sgpr > 30
                || used[usize::from(sgpr)]
                || used[usize::from(sgpr) + 1]
                || map.insert(resource, sgpr).is_some()
            {
                return Err(DxilError::InvalidProgram(
                    "overlapping or invalid root buffer mapping",
                ));
            }
            used[usize::from(sgpr)..usize::from(sgpr) + 2].fill(true);
        }
        Ok(Self {
            module: SsaModule::new(group),
            current_block: 0,
            addresses: BTreeMap::new(),
            bindings: map,
        })
    }

    fn new_block(&mut self) -> usize {
        self.module.new_block()
    }

    fn set_block(&mut self, block: usize) {
        self.current_block = block;
    }

    fn set_terminator(&mut self, term: crate::ssa::Terminator) {
        self.module.blocks[self.current_block].term = term;
    }

    fn emit(&mut self, ty: Ty, op: SsaOp) -> ValueId {
        self.module.emit(self.current_block, ty, op)
    }

    fn constant(&mut self, n: u32) -> ValueId {
        self.emit(Ty::U32, SsaOp::ConstU32(n))
    }

    fn thread_id(&mut self, axis: u8) -> Result<ValueId, DxilError> {
        if axis > 2 {
            return Err(DxilError::InvalidProgram("invalid dispatch thread ID axis"));
        }
        Ok(self.emit(Ty::U32, SsaOp::ThreadId(axis)))
    }

    fn address(&mut self, resource: RawBuffer, offset: ValueId) -> Result<ValueId, DxilError> {
        let base = if let Some(&base) = self.addresses.get(&resource) {
            base
        } else {
            let sgpr = *self
                .bindings
                .get(&resource)
                .ok_or(DxilError::UnboundBuffer(resource))?;
            let lo = self.emit(Ty::U32, SsaOp::PushConstSgpr(sgpr));
            let hi = self.emit(Ty::U32, SsaOp::PushConstSgpr(sgpr + 1));
            let base = self.emit(Ty::U64, SsaOp::PackU64 { lo, hi });
            self.addresses.insert(resource, base);
            base
        };
        let zero = self.constant(0);
        let offset = self.emit(
            Ty::U64,
            SsaOp::PackU64 {
                lo: offset,
                hi: zero,
            },
        );
        Ok(self.emit(Ty::U64, SsaOp::AddU64(base, offset)))
    }

    fn load_word(&mut self, address: ValueId, component: u8) -> ValueId {
        self.emit(
            Ty::U32,
            SsaOp::BdaLoad {
                addr: address,
                byte_offset: 4 * u32::from(component),
                count: 1,
            },
        )
    }

    fn store_word(&mut self, address: ValueId, component: u8, value: ValueId) {
        self.emit(
            Ty::U32,
            SsaOp::BdaStore {
                addr: address,
                byte_offset: 4 * u32::from(component),
                values: vec![value],
            },
        );
    }

    fn finish(mut self) -> Vec<u32> {
        crate::opt::optimize_dword_aligned(&mut self.module);
        crate::spirv::emit_spirv(&self.module)
    }
}
