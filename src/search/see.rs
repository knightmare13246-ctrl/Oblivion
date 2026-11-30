use crate::attacks::{bishop_attacks, rook_attacks};
use crate::bitboard::Bitboard;
use crate::board::Board;
use crate::types::{Color, Move, PieceType};

const SEE_VALUES: [i32; 6] = [100, 320, 330, 500, 900, 20_000];

#[inline(always)]
pub const fn piece_value(pt: PieceType) -> i32 {
    SEE_VALUES[pt.index()]
}

pub fn see(board: &Board, mv: Move, threshold: i32) -> bool {
    let from = mv.from_sq();
    let to = mv.to_sq();

    let next_victim = if let Some(promo) = mv.promo_piece() {
        promo
    } else {
        board.mailbox[from.index()]
            .map(|p| p.piece_type())
            .unwrap_or(PieceType::Pawn)
    };

    let mut balance = if mv.is_ep() {
        piece_value(PieceType::Pawn)
    } else if let Some(cap) = board.mailbox[to.index()] {
        piece_value(cap.piece_type())
    } else {
        0
    };

    if let Some(promo) = mv.promo_piece() {
        balance += piece_value(promo) - piece_value(PieceType::Pawn);
    }

    balance -= threshold;
    if balance < 0 {
        return false;
    }

    balance -= piece_value(next_victim);
    if balance >= 0 {
        return true;
    }

    let mut occ = board.all_occ ^ Bitboard::from_sq(from);
    if mv.is_ep() {
        let ep_cap_sq = match board.side_to_move {
            Color::White => crate::types::Square::new(to.0 - 8),
            Color::Black => crate::types::Square::new(to.0 + 8),
        };
        occ ^= Bitboard::from_sq(ep_cap_sq);
    }

    let diag_sliders = board.piece_bb(Color::White, PieceType::Bishop)
        | board.piece_bb(Color::Black, PieceType::Bishop)
        | board.piece_bb(Color::White, PieceType::Queen)
        | board.piece_bb(Color::Black, PieceType::Queen);
    let ortho_sliders = board.piece_bb(Color::White, PieceType::Rook)
        | board.piece_bb(Color::Black, PieceType::Rook)
        | board.piece_bb(Color::White, PieceType::Queen)
        | board.piece_bb(Color::Black, PieceType::Queen);

    let mut attackers = board.attackers_to(to, occ) & occ;
    let mut stm = board.side_to_move.flip();

    loop {
        let my_att = attackers & board.occupancy[stm.index()];
        if my_att.is_empty() {
            break;
        }

        // Find least valuable attacker
        let mut att_sq = None;
        for pt in PieceType::ALL {
            let subset = my_att & board.piece_bb(stm, pt);
            if subset.is_not_empty() {
                att_sq = Some((pt, subset.lsb()));
                break;
            }
        }
        let (pt, sq) = match att_sq {
            Some(x) => x,
            None => break,
        };

        occ ^= Bitboard::from_sq(sq);
        if matches!(pt, PieceType::Pawn | PieceType::Bishop | PieceType::Queen) {
            attackers |= bishop_attacks(to, occ) & diag_sliders;
        }
        if matches!(pt, PieceType::Rook | PieceType::Queen) {
            attackers |= rook_attacks(to, occ) & ortho_sliders;
        }
        attackers &= occ;

        stm = stm.flip();
        balance = -balance - 1 - piece_value(pt);

        if balance >= 0 {
            // If the king made the capture and opponent still has an attacker, king capture is illegal
            if pt == PieceType::King && (attackers & board.occupancy[stm.index()]).is_not_empty() {
                stm = stm.flip();
            }
            break;
        }
    }

    stm != board.side_to_move
}
