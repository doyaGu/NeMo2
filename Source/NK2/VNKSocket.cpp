#include "VNKSocket.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <iphlpapi.h>
typedef SOCKET Handle;
typedef int SockSize;

static bool WouldBlock()
{
    int e = WSAGetLastError();
    return e == WSAEWOULDBLOCK || e == WSAEINPROGRESS;
}

static bool InitializeSockets()
{
    struct WSA
    {
        WSADATA data;
        int error;
        WSA() : error(WSAStartup(MAKEWORD(2, 2), &data)) {}
        ~WSA()
        {
            if (!error)
                WSACleanup();
        }
    };
    static WSA w;
    return w.error == 0;
}

static bool SetNonBlocking(Handle s)
{
    u_long mode = 1;
    return ioctlsocket(s, FIONBIO, &mode) == 0;
}
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <unistd.h>
#include <netdb.h>
#include <ifaddrs.h>
#include <net/if.h>
#include <cerrno>
#include <sys/socket.h>
#include <sys/select.h>
typedef int Handle;
typedef socklen_t SockSize;

static bool InitializeSockets()
{
    return true;
}

static bool WouldBlock()
{
    return errno == EAGAIN || errno == EWOULDBLOCK || errno == EINPROGRESS || errno == EINTR;
}

static bool SetNonBlocking(int s)
{
#ifdef SO_NOSIGPIPE
    int yes = 1;
    setsockopt(s, SOL_SOCKET, SO_NOSIGPIPE, &yes, sizeof(yes));
#endif
    return s < FD_SETSIZE && fcntl(s, F_SETFL, fcntl(s, F_GETFL) | O_NONBLOCK) == 0;
}
#endif
#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

#ifdef NK2_OPENSSL
#include <openssl/err.h>
#include <openssl/ssl.h>
#include <openssl/x509v3.h>

#if defined(__linux__)
// Keep the host application's SIGPIPE disposition intact when a peer closes mid-write.
static int WriteTLSSocket(BIO *bio, const char *data, int size)
{
    BIO_clear_retry_flags(bio);
    int result = ::send(BIO_get_fd(bio, NULL), data, size, MSG_NOSIGNAL);
    if (result < 0 && WouldBlock())
        BIO_set_retry_write(bio);
    return result;
}

static bool SetTLSSocket(SSL *session, Handle socket)
{
    struct Method
    {
        BIO_METHOD *Socket;
        Method() : Socket(BIO_meth_new(BIO_TYPE_SOCKET, "NK2 socket"))
        {
            const BIO_METHOD *base = BIO_s_socket();
            if (Socket && (!BIO_meth_set_create(Socket, BIO_meth_get_create(base)) ||
                           !BIO_meth_set_destroy(Socket, BIO_meth_get_destroy(base)) ||
                           !BIO_meth_set_ctrl(Socket, BIO_meth_get_ctrl(base)) ||
                           !BIO_meth_set_read(Socket, BIO_meth_get_read(base)) ||
                           !BIO_meth_set_write(Socket, WriteTLSSocket)))
            {
                BIO_meth_free(Socket);
                Socket = NULL;
            }
        }
        ~Method() { BIO_meth_free(Socket); }
    };
    static Method method;
    if (!method.Socket)
        return false;
    BIO *bio = BIO_new(method.Socket);
    if (!bio)
        return false;
    if (BIO_set_fd(bio, socket, BIO_NOCLOSE) <= 0)
    {
        BIO_free(bio);
        return false;
    }
    SSL_set_bio(session, bio, bio);
    return true;
}
#else
static bool SetTLSSocket(SSL *session, Handle socket)
{
    return SSL_set_fd(session, (int)socket) == 1;
}
#endif

static bool TLSWouldBlock(SSL *session, int result)
{
    int error = SSL_get_error(session, result);
    return error == SSL_ERROR_WANT_READ || error == SSL_ERROR_WANT_WRITE;
}
#endif

static bool ResolveAddress(const char *host, uint16_t port, sockaddr_in &a)
{
    if (!host || !host[0] || !InitializeSockets())
        return false;
    memset(&a, 0, sizeof(a));
    a.sin_family = AF_INET;
    a.sin_port = htons(port);
    if (inet_pton(AF_INET, host, &a.sin_addr) == 1)
        return true;
    addrinfo hints = {}, *res = NULL;
    hints.ai_family = AF_INET;
    if (getaddrinfo(host, NULL, &hints, &res))
        return false;
    a.sin_addr = reinterpret_cast<sockaddr_in *>(res->ai_addr)->sin_addr;
    freeaddrinfo(res);
    return true;
}

bool VNKGetLocalHost(XString &name, XString &ip)
{
    char n[256] = {}, buf[INET_ADDRSTRLEN];
    sockaddr_in a;
    if (!InitializeSockets() || gethostname(n, 255) || !ResolveAddress(n, 0, a) ||
        !inet_ntop(AF_INET, &a.sin_addr, buf, sizeof(buf)))
        return false;
    name = n;
    ip = buf;
    return true;
}

void VNKSocket::Close()
{
#ifdef NK2_OPENSSL
    SSL_free(tls);
    tls = NULL;
    SSL_CTX_free(listener);
    listener = NULL;
    retry = 0;
#endif
    if (Valid())
    {
#ifdef _WIN32
        closesocket(Handle(fd));
#else
        ::close(Handle(fd));
#endif
    }
    fd = -1;
    pending = false;
    in.Clear();
    out.Clear();
    offset = 0;
}

bool VNKSocket::Open(const char *host, uint16_t p, bool datagram, bool server)
{
    Close();
    sockaddr_in a;
    if (!ResolveAddress(host, p, a))
        return false;
    udp = datagram;
    sent = received = 0;
    Handle s = ::socket(AF_INET, udp ? SOCK_DGRAM : SOCK_STREAM, 0);
    fd = intptr_t(s);
    if (!Valid())
        return false;
    if (!SetNonBlocking(s))
    {
        Close();
        return false;
    }
    if (server)
    {
        if (::bind(s, (sockaddr *)&a, sizeof(a)) || (!udp && ::listen(s, 64)))
        {
            Close();
            return false;
        }
    }
    else if (::connect(s, (sockaddr *)&a, sizeof(a)))
    {
        if (!WouldBlock())
        {
            Close();
            return false;
        }
        pending = true;
    }
    return true;
}

bool VNKSocket::Listen(const char *host, uint16_t p, bool d)
{
    return Open(host, p, d, true);
}

bool VNKSocket::Connect(const char *host, uint16_t p, bool d)
{
    return Open(host, p, d, false);
}

bool VNKSocket::Accept(VNKSocket &client)
{
    Handle s = ::accept(Handle(fd), NULL, NULL);
    if (intptr_t(s) == -1)
        return false;
    client.Close();
    client.fd = intptr_t(s);
    client.udp = false;
    client.sent = client.received = 0;
#ifdef NK2_OPENSSL
    if (listener)
    {
        client.tls = SSL_new(listener);
        if (!client.tls || !SetTLSSocket(client.tls, s))
        {
            client.Close();
            return false;
        }
        SSL_set_accept_state(client.tls);
    }
#endif
    if (!SetNonBlocking(s))
    {
        client.Close();
        return false;
    }
    return true;
}

uint16_t VNKSocket::GetPort() const
{
    sockaddr_in a = {};
    SockSize len = sizeof(a);
    return getsockname(Handle(fd), (sockaddr *)&a, &len) ? 0 : ntohs(a.sin_port);
}

bool VNKSocket::ListenTLS(const char *host, uint16_t port, const char *certificate, const char *key)
{
#ifdef NK2_OPENSSL
    if (!certificate || !key || !Listen(host, port))
        return false;
    listener = SSL_CTX_new(TLS_server_method());
    if (listener && SSL_CTX_set_min_proto_version(listener, TLS1_2_VERSION) &&
        SSL_CTX_use_certificate_chain_file(listener, certificate) == 1 &&
        SSL_CTX_use_PrivateKey_file(listener, key, SSL_FILETYPE_PEM) == 1 &&
        SSL_CTX_check_private_key(listener) == 1)
    {
        SSL_CTX_set_mode(listener, SSL_MODE_ACCEPT_MOVING_WRITE_BUFFER);
        return true;
    }
#endif
    Close();
    return false;
}

bool VNKSocket::StartTLS(const char *host)
{
#ifdef NK2_OPENSSL
    if (!Valid() || udp || tls || !host || !*host)
        return false;
    SSL_CTX *ctx = SSL_CTX_new(TLS_client_method());
    if (ctx)
    {
        SSL_CTX_set_verify(ctx, SSL_VERIFY_PEER, NULL);
        SSL_CTX_set_mode(ctx, SSL_MODE_ACCEPT_MOVING_WRITE_BUFFER);
        if (SSL_CTX_set_min_proto_version(ctx, TLS1_2_VERSION) && SSL_CTX_set_default_verify_paths(ctx))
            tls = SSL_new(ctx);
        SSL_CTX_free(ctx);
    }
    if (tls && SetTLSSocket(tls, Handle(fd)))
    {
        SSL_set_connect_state(tls);
        in_addr ip;
        if (inet_pton(AF_INET, host, &ip) == 1)
        {
            if (X509_VERIFY_PARAM_set1_ip_asc(SSL_get0_param(tls), host) == 1)
                return true;
        }
        else if (SSL_set_tlsext_host_name(tls, host) && SSL_set1_host(tls, host))
            return true;
    }
#endif
    Close();
    return false;
}

bool VNKSocket::Handshake()
{
#ifdef NK2_OPENSSL
    if (tls && !SSL_is_init_finished(tls))
    {
        ERR_clear_error();
        int result = SSL_do_handshake(tls);
        if (result != 1)
        {
            if (!TLSWouldBlock(tls, result))
                Close();
            return false;
        }
    }
#endif
    return Valid();
}

bool VNKSocket::Connected()
{
    if (!pending)
        return Handshake();
    Handle s = Handle(fd);
    fd_set writes, errors;
    FD_ZERO(&writes);
    FD_ZERO(&errors);
    FD_SET(s, &writes);
    FD_SET(s, &errors);
    timeval tv = {};
    int result = select(int(s + 1), NULL, &writes, &errors, &tv);
    if (!result)
        return false;
    int error = 0;
    SockSize n = sizeof(error);
    if (result < 0 || getsockopt(s, SOL_SOCKET, SO_ERROR, (char *)&error, &n) || error)
    {
        Close();
        return false;
    }
    pending = false;
    return Handshake();
}

bool VNKSocket::Send(const VNKByteArray &p)
{
    if (!Valid() || !p.Size() || p.Size() > VNK_MAX_PACKET_SIZE)
        return false;
    if (udp)
    {
        int n = ::send(Handle(fd), (const char *)p.Begin(), int(p.Size()), MSG_NOSIGNAL);
        if (n > 0)
            sent += n;
        return n == int(p.Size());
    }
    if (out.Size() + p.Size() > 4 * VNK_MAX_PACKET_SIZE)
    {
        Close();
        return false;
    }
    int pos = out.Size();
    out.Resize(pos + p.Size());
    if (p.Size())
        memcpy(out.Begin() + pos, p.Begin(), p.Size());
    return true;
}

bool VNKSocket::Flush()
{
    if (!Connected())
        return Valid();
    while (offset < out.Size())
    {
        int n;
#ifdef NK2_OPENSSL
        if (tls)
        {
            // A nonblocking retry must use the same bytes even if more packets were queued.
            if (!retry)
                retry = out.Size() - offset;
            ERR_clear_error();
            n = SSL_write(tls, out.Begin() + offset, retry);
            if (n <= 0 && TLSWouldBlock(tls, n))
                break;
            retry = 0;
        }
        else
#endif
        {
            n = ::send(Handle(fd), (const char *)out.Begin() + offset, out.Size() - offset, MSG_NOSIGNAL);
            if (n < 0 && WouldBlock())
                break;
        }
        if (n <= 0)
        {
            Close();
            return false;
        }
        sent += n;
        offset += n;
    }
    if (offset == out.Size())
    {
        offset = 0;
        out.Clear();
    }
    return true;
}

bool VNKSocket::Poll(XClassArray<VNKByteArray> &packets)
{
    if (!Flush())
        return false;
    if (pending)
        return true;
#ifdef NK2_OPENSSL
    if (tls && (!SSL_is_init_finished(tls) || retry))
        return true;
#endif
    uint8_t buf[65536];
    for (int attempt = 0; attempt < 32; ++attempt)
    {
        int n;
#ifdef NK2_OPENSSL
        if (tls)
        {
            ERR_clear_error();
            n = SSL_read(tls, buf, sizeof(buf));
            if (n <= 0 && TLSWouldBlock(tls, n))
                break;
        }
        else
#endif
        {
            n = ::recv(Handle(fd), (char *)buf, sizeof(buf), 0);
            if (n < 0 && WouldBlock())
                break;
        }
        if (n <= 0)
        {
            Close();
            return false;
        }
        received += n;
        if (udp)
        {
            VNKByteArray packet;
            packet.Resize(n);
            memcpy(packet.Begin(), buf, n);
            packets.PushBack(packet);
            continue;
        }
        int pos = in.Size();
        in.Resize(pos + n);
        memcpy(in.Begin() + pos, buf, n);
        size_t begin = 0;
        while (in.Size() - begin >= 4)
        {
            VNKMessageReader r(in);
            r.pos = begin;
            size_t len = r.Dword();
            if (len < 4 || len > VNK_MAX_PACKET_SIZE)
            {
                Close();
                return false;
            }
            if (in.Size() - begin < len)
                break;
            VNKByteArray packet;
            packet.Resize((int)len);
            memcpy(packet.Begin(), in.Begin() + begin, len);
            packets.PushBack(packet);
            begin += len;
        }
        if (begin)
        {
            int remaining = in.Size() - (int)begin;
            if (remaining)
                memmove(in.Begin(), in.Begin() + begin, remaining);
            in.Resize(remaining);
        }
    }
    return true;
}

bool VNKSocket::SendTo(const VNKByteArray &data, const char *host, uint16_t port)
{
    sockaddr_in a;
    if (!udp || !ResolveAddress(host, port, a) || data.Size() > 65507)
        return false;
    int yes = 1;
    setsockopt(Handle(fd), SOL_SOCKET, SO_BROADCAST, (const char *)&yes, sizeof(yes));
    return ::sendto(Handle(fd), (const char *)data.Begin(), int(data.Size()), 0, (sockaddr *)&a, sizeof(a)) ==
           int(data.Size());
}

bool VNKSocket::ReceiveFrom(VNKByteArray &b, XString &host, uint16_t &p)
{
    sockaddr_in a = {};
    SockSize n = sizeof(a);
    char ip[INET_ADDRSTRLEN];
    b.Resize(65536);
    int size = recvfrom(Handle(fd), (char *)b.Begin(), int(b.Size()), 0, (sockaddr *)&a, &n);
    if (size <= 0 || !inet_ntop(AF_INET, &a.sin_addr, ip, sizeof(ip)))
        return false;
    b.Resize(size);
    host = ip;
    p = ntohs(a.sin_port);
    return true;
}

bool VNKSocket::GetPeerAddress(XString &address) const
{
    sockaddr_in a = {};
    SockSize size = sizeof(a);
    char ip[INET_ADDRSTRLEN];
    if (getpeername(Handle(fd), (sockaddr *)&a, &size) || !inet_ntop(AF_INET, &a.sin_addr, ip, sizeof(ip)))
        return false;
    address = ip;
    return true;
}

static void AddInterface(XClassArray<VNKInetInterface> &list, const sockaddr *a, const char *name, int up,
                         int loopback)
{
    if (!a || a->sa_family != AF_INET)
        return;
    char ip[INET_ADDRSTRLEN];
    if (!inet_ntop(AF_INET, &((const sockaddr_in *)a)->sin_addr, ip, sizeof(ip)))
        return;
    VNKInetInterface item;
    item.Address = ip;
    item.Name = name;
    item.Up = up;
    item.Loopback = loopback;
    list.PushBack(item);
}

void VNKGetNetworkInterfaces(XClassArray<VNKInetInterface> &list)
{
    list.Clear();
#ifdef _WIN32
    if (!InitializeSockets())
        return;
    ULONG length = 15000;
    VNKByteArray buffer;
    for (int i = 0; i < 3; ++i)
    {
        buffer.Resize(length);
        IP_ADAPTER_ADDRESSES *first = (IP_ADAPTER_ADDRESSES *)buffer.Begin();
        ULONG result = GetAdaptersAddresses(AF_INET, 0, NULL, first, &length);
        if (result == ERROR_BUFFER_OVERFLOW)
            continue;
        if (result != NO_ERROR)
            return;
        for (IP_ADAPTER_ADDRESSES *it = first; it; it = it->Next)
        {
            char name[1024];
            if (!WideCharToMultiByte(CP_UTF8, 0, it->FriendlyName, -1, name, sizeof(name), NULL, NULL))
                name[0] = 0;
            for (IP_ADAPTER_UNICAST_ADDRESS *ip = it->FirstUnicastAddress; ip; ip = ip->Next)
                AddInterface(list, ip->Address.lpSockaddr, name, it->OperStatus == IfOperStatusUp,
                             it->IfType == IF_TYPE_SOFTWARE_LOOPBACK);
        }
        return;
    }
#else
    ifaddrs *first = NULL;
    if (getifaddrs(&first))
        return;
    for (ifaddrs *it = first; it; it = it->ifa_next)
        AddInterface(list, it->ifa_addr, it->ifa_name, (it->ifa_flags & IFF_UP) != 0,
                     (it->ifa_flags & IFF_LOOPBACK) != 0);
    freeifaddrs(first);
#endif
}
