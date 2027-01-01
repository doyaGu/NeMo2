#ifndef NK2_VNKMESSAGEBUFFER_H
#define NK2_VNKMESSAGEBUFFER_H

#include <cstdint>
#include <cstring>
#include "XArray.h"
#include "XClassArray.h"
#include "XString.h"
#include <stdexcept>

#if defined(_WIN32) && !defined(NK2_STATIC)
#ifdef NK2_EXPORTS
#define NK2_API __declspec(dllexport)
#else
#define NK2_API __declspec(dllimport)
#endif
#else
#define NK2_API
#endif

typedef XArray<uint8_t> VNKByteArray;

inline bool VNKEqualBuffers(const VNKByteArray &a, const VNKByteArray &b)
{
    return a.Size() == b.Size() && (!a.Size() || memcmp(a.Begin(), b.Begin(), a.Size()) == 0);
}

const int VNK_MAX_PACKET_SIZE = 1024 * 1024;
struct VNKInvalidMessage : std::runtime_error
{
    VNKInvalidMessage() : std::runtime_error("Invalid NK2 message") {}
};

struct VNKMessageWriter
{
    VNKByteArray data;
    void Byte(uint8_t x)
    {
        if (data.Size() >= VNK_MAX_PACKET_SIZE)
            throw VNKInvalidMessage();
        data.PushBack(x);
    }
    void Word(uint16_t x)
    {
        Byte(uint8_t(x));
        Byte(uint8_t(x >> 8));
    }
    void Dword(uint32_t x)
    {
        Word(uint16_t(x));
        Word(uint16_t(x >> 16));
    }
    void Float(float f)
    {
        uint32_t x;

        memcpy(&x, &f, 4);
        Dword(x);
    }
    void Write(const void *p, size_t n)
    {
        if (n > VNK_MAX_PACKET_SIZE || (size_t)data.Size() > VNK_MAX_PACKET_SIZE - n)
            throw VNKInvalidMessage();
        if (n)
        {
            int pos = data.Size();
            data.Resize(pos + (int)n);
            memcpy(data.Begin() + pos, p, n);
        }
    }
    void Append(const VNKByteArray &b) { Write(b.Begin(), b.Size()); }
    void String(const char *s)
    {
        if (!s)
            s = "";
        size_t len = strlen(s);
        if (len >= 65535)
            throw VNKInvalidMessage();
        Write(s, len + 1);
    }
    void Block(const VNKByteArray &b)
    {
        if (b.Size() > 65535)
            throw VNKInvalidMessage();
        Word(uint16_t(b.Size()));
        Append(b);
    }
};

struct VNKMessageReader
{
    const VNKByteArray &data;
    size_t pos;
    explicit VNKMessageReader(const VNKByteArray &b) : data(b), pos(0) {}
    size_t Remaining() const
    {
        if (pos > (size_t)data.Size())
            throw VNKInvalidMessage();
        return data.Size() - pos;
    }
    const uint8_t *Take(size_t n)
    {
        if (n > Remaining())
            throw VNKInvalidMessage();
        pos += n;
        return data.Begin() + pos - n;
    }
    uint8_t Byte() { return *Take(1); }
    uint16_t Word()
    {
        const uint8_t *p = Take(2);
        return uint16_t(p[0] | (p[1] << 8));
    }
    uint32_t Dword()
    {
        uint32_t lo = Word();
        return lo | (uint32_t(Word()) << 16);
    }
    float Float()
    {
        uint32_t v = Dword();
        float f;
        memcpy(&f, &v, 4);
        return f;
    }
    const char *String()
    {
        size_t i = pos;
        while (Byte() != 0)
        {
        }
        if (pos - i > 65535)
            throw VNKInvalidMessage();
        return (const char *)data.Begin() + i;
    }
    VNKByteArray Read(size_t n)
    {
        VNKByteArray result;
        if (n)
        {
            const uint8_t *p = Take(n);
            result.Resize((int)n);
            memcpy(result.Begin(), p, n);
        }
        return result;
    }
    VNKByteArray Block() { return Read(Word()); }
};

struct VNKMessage
{
    VNKMessage() : module(0), code(0) {}
    VNKMessage(uint8_t number, uint16_t type, const VNKByteArray &data) : module(number), code(type), body(data) {}
    uint8_t module;
    uint16_t code;
    VNKByteArray body;
};
NK2_API VNKByteArray VNKWritePacket(const VNKMessage &msg);
NK2_API XClassArray<VNKMessage> VNKReadPacket(const VNKByteArray &packet);

#endif
