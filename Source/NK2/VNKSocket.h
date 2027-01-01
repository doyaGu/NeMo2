#ifndef NK2_VNKSOCKET_H
#define NK2_VNKSOCKET_H

#include "VNKMessageBuffer.h"

struct ssl_st;
struct ssl_ctx_st;

class VNKSocket
{
public:
    VNKSocket()
        : sent(0), received(0), fd(-1), pending(false), udp(false), offset(0), listener(NULL), tls(NULL), retry(0)
    {
    }
    ~VNKSocket() { Close(); }
    NK2_API bool Listen(const char *host, uint16_t port, bool datagram = false);
    NK2_API bool Connect(const char *host, uint16_t port, bool datagram = false);
    NK2_API bool Accept(VNKSocket &client);
    NK2_API bool Connected();
    NK2_API bool StartTLS(const char *host);
    NK2_API bool ListenTLS(const char *host, uint16_t port, const char *certificate, const char *key);
    bool Valid() const { return fd != -1; }
    NK2_API bool GetPeerAddress(XString &address) const;
    NK2_API uint16_t GetPort() const;
    NK2_API void Close();
    NK2_API bool Send(const VNKByteArray &packet);
    NK2_API bool Flush();
    NK2_API bool Poll(XClassArray<VNKByteArray> &packets);
    NK2_API bool SendTo(const VNKByteArray &, const char *host, uint16_t port);
    NK2_API bool ReceiveFrom(VNKByteArray &, XString &host, uint16_t &port);
    uint64_t sent, received;

private:
    VNKSocket(const VNKSocket &);
    VNKSocket &operator=(const VNKSocket &);

    intptr_t fd;
    bool pending, udp;
    VNKByteArray in, out;
    int offset;
    ssl_ctx_st *listener;
    ssl_st *tls;
    int retry;
    bool Handshake();
    NK2_API bool Open(const char *, uint16_t, bool, bool);
};
struct VNKInetInterface
{
    XString Address, Name;
    int Up, Loopback;
};

NK2_API void VNKGetNetworkInterfaces(XClassArray<VNKInetInterface> &interfaces);
NK2_API bool VNKGetLocalHost(XString &name, XString &address);

#endif
