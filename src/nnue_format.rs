use crate::bitboard::Bitboard;
use crate::board::Board;
use crate::types::{Color, Piece, PieceType, Square};

pub const NNUE_FEATURES: usize = 768;
pub const NNUE_HIDDEN: usize = 256;
pub const NNUE_QA: i16 = 255;
pub const NNUE_QB: i16 = 64;
pub const NNUE_SCALE: i32 = 400;
pub const ONUE_MAGIC: &[u8; 8] = b"ONUE0001";

#[repr(C)]
#[derive(Copy, Clone, Default)]
pub struct ObinRecord {
    pub occ: u64,
    pub pieces: [u8; 16],
    pub stm: u8,
    pub castling: u8,
    pub ep_file: u8,
    pub wdl: u8,
    pub eval: i16,
    pub pad: u16,
}

const _: () = assert!(std::mem::size_of::<ObinRecord>() == 32);

impl ObinRecord {
    pub fn from_board(board: &Board, eval: i32, white_wdl: u8) -> Self {
        let mut rec = ObinRecord {
            occ: board.all_occ.0,
            pieces: [0; 16],
            stm: board.side_to_move.index() as u8,
            castling: board.castling_rights,
            ep_file: board.ep_square.map(|s| s.file()).unwrap_or(255),
            wdl: match board.side_to_move {
                Color::White => white_wdl,
                Color::Black => 2 - white_wdl,
            },
            eval: eval.clamp(-30_000, 30_000) as i16,
            pad: 0,
        };

        let mut bb = board.all_occ;
        let mut i = 0usize;
        while bb.is_not_empty() && i < 32 {
            let sq = bb.pop_lsb();
            let p = board.mailbox[sq.index()].unwrap().0;
            if (i & 1) == 0 {
                rec.pieces[i >> 1] |= p & 0x0F;
            } else {
                rec.pieces[i >> 1] |= (p & 0x0F) << 4;
            }
            i += 1;
        }
        rec
    }

    pub fn to_bytes(&self) -> [u8; 32] {
        let mut out = [0u8; 32];
        out[0..8].copy_from_slice(&self.occ.to_le_bytes());
        out[8..24].copy_from_slice(&self.pieces);
        out[24] = self.stm;
        out[25] = self.castling;
        out[26] = self.ep_file;
        out[27] = self.wdl;
        out[28..30].copy_from_slice(&self.eval.to_le_bytes());
        out[30..32].copy_from_slice(&self.pad.to_le_bytes());
        out
    }

    pub fn from_bytes(b: &[u8; 32]) -> Self {
        let mut pieces = [0u8; 16];
        pieces.copy_from_slice(&b[8..24]);
        ObinRecord {
            occ: u64::from_le_bytes(b[0..8].try_into().unwrap()),
            pieces,
            stm: b[24],
            castling: b[25],
            ep_file: b[26],
            wdl: b[27],
            eval: i16::from_le_bytes(b[28..30].try_into().unwrap()),
            pad: u16::from_le_bytes(b[30..32].try_into().unwrap()),
        }
    }

    /// Extracts `(white_pov_features, black_pov_features)` into fixed-size buffers.
    pub fn extract_features(&self, w_feats: &mut [u16; 32], b_feats: &mut [u16; 32]) -> usize {
        let mut bb = Bitboard(self.occ);
        let mut count = 0usize;
        while bb.is_not_empty() && count < 32 {
            let sq = bb.pop_lsb();
            let raw = if (count & 1) == 0 {
                self.pieces[count >> 1] & 0x0F
            } else {
                self.pieces[count >> 1] >> 4
            };
            let piece = Piece(raw);
            w_feats[count] = feature_index(Color::White, piece, sq) as u16;
            b_feats[count] = feature_index(Color::Black, piece, sq) as u16;
            count += 1;
        }
        count
    }
}

#[inline(always)]
pub const fn feature_index(perspective: Color, piece: Piece, sq: Square) -> usize {
    match perspective {
        Color::White => piece.index() * 64 + sq.index(),
        Color::Black => {
            let flipped = Piece::new(piece.color().flip(), piece.piece_type());
            flipped.index() * 64 + sq.mirror_vertical().index()
        }
    }
}

#[inline(always)]
pub fn piece_from_san_char(c: char) -> PieceType {
    match c {
        'N' => PieceType::Knight,
        'B' => PieceType::Bishop,
        'R' => PieceType::Rook,
        'Q' => PieceType::Queen,
        'K' => PieceType::King,
        _ => PieceType::Pawn,
    }
}
