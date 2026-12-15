// Export Fathom's two header-only entry points to Rust.
#include <stddef.h>
#include <tbprobe.h>

// Mirrors ProbePosition in ffi.rs.
struct ProbePosition {
    uint64_t white, black, kings, queens, rooks, bishops, knights, pawns;
    unsigned rule50, castling, ep;
    bool white_to_move;
};

unsigned logistician_probe_wdl(const struct ProbePosition *p)
{
    return tb_probe_wdl(p->white, p->black, p->kings, p->queens, p->rooks,
                        p->bishops, p->knights, p->pawns, p->rule50,
                        p->castling, p->ep, p->white_to_move);
}

unsigned logistician_probe_root(const struct ProbePosition *p)
{
    return tb_probe_root(p->white, p->black, p->kings, p->queens, p->rooks,
                         p->bishops, p->knights, p->pawns, p->rule50,
                         p->castling, p->ep, p->white_to_move, NULL);
}
