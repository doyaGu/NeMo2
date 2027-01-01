#include "VNKMessageBuffer.h"

VNKByteArray VNKWritePacket(const VNKMessage &msg)
{
    if (msg.body.Size() > VNK_MAX_PACKET_SIZE - 11)
        throw VNKInvalidMessage();
    VNKMessageWriter w;
    w.Dword(uint32_t(msg.body.Size() + 11));
    w.Dword(uint32_t(msg.body.Size() + 7));
    w.Byte(msg.module);
    w.Word(msg.code);
    w.Append(msg.body);
    return w.data;
}

XClassArray<VNKMessage> VNKReadPacket(const VNKByteArray &p)
{
    VNKMessageReader r(p);
    if (p.Size() > VNK_MAX_PACKET_SIZE || r.Dword() != p.Size())
        throw VNKInvalidMessage();
    XClassArray<VNKMessage> result;
    while (r.Remaining())
    {
        uint32_t n = r.Dword();
        if (n < 7 || n - 4 > r.Remaining() || result.Size() >= 4096)
            throw VNKInvalidMessage();
        VNKMessage m;
        m.module = r.Byte();
        m.code = r.Word();
        m.body = r.Read(n - 7);
        result.PushBack(m);
    }
    return result;
}
