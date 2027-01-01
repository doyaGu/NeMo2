#include "VSServer2.h"

static const uint32_t MultiuserGuid1 = 0x3D6445EB;
static const uint32_t MultiuserGuid2 = 0x15AD5B78;

void VSClient2::Send(uint16_t code, const VNKMessageWriter &message, uint8_t module)
{
    Tcp.Send(VNKWritePacket(VNKMessage(module, code, message.data)));
}

void VSClient2::Error(uint16_t code, uint16_t command)
{
    VNKMessageWriter w;
    w.Word(command);
    Send(code, w);
}

VSServer2::VSServer2()
    : m_Limit(0), m_ClientSeed(1), m_SessionSeed(1), m_Secured(false), m_Embedded(false), m_Verifier(NULL)
{
}

VSServer2::~VSServer2()
{
    Stop();
}

bool VSServer2::Start(const char *host, uint16_t port, int limit, bool embedded)
{
    if (Running() || limit <= 0 || limit > 65535 || !m_Listener.Listen(host, port))
        return false;
    m_Limit = limit;
    m_Host = host;
    m_Embedded = embedded;
    if (embedded || m_Host == "0.0.0.0")
        m_Discovery.Listen("0.0.0.0", embedded ? 18023 : 18022, true);
    return true;
}

bool VSServer2::StartSecure(const char *host, uint16_t port, int limit, const char *certificate, const char *key,
                            const uint32_t application[4])
{
    if (Running() || !application || limit <= 0 || limit > 65535 ||
        !m_Listener.ListenTLS(host, port, certificate, key))
        return false;
    m_Limit = limit;
    m_Host = host;
    m_Secured = true;
    memcpy(m_Application, application, sizeof(m_Application));
    return true;
}

bool VSServer2::StartVCrypt(const char *host, uint16_t port, int limit, VSLoginVerifier2 &verifier)
{
    if (!Start(host, port, limit, false))
        return false;
    m_Verifier = &verifier;
    return true;
}

void VSServer2::Stop()
{
    m_Listener.Close();
    m_Discovery.Close();
    for (ClientTable::Iterator it = m_Clients.Begin(); it != m_Clients.End(); ++it)
        delete *it;
    m_Clients.Clear();
    for (SessionTable::Iterator room = m_Sessions.Begin(); room != m_Sessions.End(); ++room)
        delete *room;
    m_Sessions.Clear();
    m_Limit = 0;
    m_ClientSeed = m_SessionSeed = 1;
    m_Verifier = NULL;
    m_Secured = false;
    m_Embedded = false;
}

uint16_t VSServer2::NextID(uint32_t &seed)
{
    // The embedded server uses separate sequences for client and session handles.
    seed = seed * 214013u + 2531011u;
    return uint16_t((seed >> 16) & 0x7fff);
}

void VSServer2::Process()
{
    if (!Running())
        return;
    if (m_Discovery.Valid())
    {
        VNKByteArray packet;
        XString host;
        uint16_t port;
        if (m_Discovery.ReceiveFrom(packet, host, port) && packet.Size() == 10)
        {
            VNKMessageReader r(packet);
            if (r.Dword() == 10 && r.Dword() == 6 && r.Word() == 25)
            {
                VNKMessageWriter w;
                w.Dword(20);
                w.Dword(16);
                w.Word(26);
                w.Word(GetPort());
                w.Dword(MultiuserGuid1);
                w.Dword(MultiuserGuid2);
                m_Discovery.SendTo(w.data, host.CStr(), port);
            }
        }
    }
    for (int i = 0; i < 16; ++i)
    {
        VSClient2 *client = new VSClient2;
        if (!m_Listener.Accept(client->Tcp))
        {
            delete client;
            break;
        }
        if (m_Clients.Size() >= m_Limit)
        {
            client->Send(121, VNKMessageWriter(), 0);
            client->Tcp.Flush();
            delete client;
            continue;
        }
        uint16_t id = NextID(m_ClientSeed);
        while (!id || m_Clients.IsHere(id))
            ++id;
        client->ID = id;
        m_Clients.Insert(id, client);
    }
    for (ClientTable::Iterator it = m_Clients.Begin(); it != m_Clients.End();)
    {
        VSClient2 &client = **it;
        try
        {
            XClassArray<VNKByteArray> packets;
            client.Tcp.Poll(packets);
            if (!client.Ready && client.Timer.Current() > 10000)
                client.Tcp.Close();
            if (client.Udp.Valid())
            {
                VNKByteArray packet;
                XString remote;
                uint16_t port;
                for (int i = 0; i < 32 && client.Udp.ReceiveFrom(packet, remote, port); ++i)
                {
                    bool ping = VNKEqualBuffers(packet, VNKWritePacket(VNKMessage(0, 17, VNKByteArray())));
                    if (!client.Port && ping && remote == client.Address)
                        client.Port = port;
                    if (remote != client.Address || client.Port != port)
                        continue;
                    if (ping)
                        client.Udp.SendTo(packet, remote.CStr(), port);
                    else
                        packets.PushBack(packet);
                }
            }
            for (int i = 0; client.Tcp.Valid() && i < packets.Size(); ++i)
            {
                XClassArray<VNKMessage> messages = VNKReadPacket(packets[i]);
                for (int j = 0; j < messages.Size() && client.Tcp.Valid(); ++j)
                    Receive(client, messages[j]);
            }
            if (client.Tcp.Valid())
                client.Tcp.Flush();
        }
        catch (const VNKInvalidMessage &)
        {
            client.Tcp.Close();
        }
        if (!client.Tcp.Valid())
        {
            LeaveSession(client, false);
            delete &client;
            it = m_Clients.Remove(it);
        }
        else
            ++it;
    }
}

void VSServer2::Receive(VSClient2 &client, const VNKMessage &message)
{
    VNKMessageReader r(message.body);
    uint16_t code = message.code;
    if (message.module)
    {
        if (!client.Ready || !client.Multiuser || message.module != 1)
            throw VNKInvalidMessage();
        ReceiveSession(client, code, r);
        return;
    }
    VNKMessageWriter w;
    if (code == 18 && !client.Ready)
    {
        w.Dword(client.ID);
        client.Send(20, w, 0);
        client.Challenged = 1;
    }
    else if ((code == 21 || code == 22 || code == 27 || code == 28 || code == 29) && client.Challenged &&
             !client.Ready)
    {
        bool vcrypt = code == 27 || code == 28;
        bool dual = code == 22 || code == 28 || code == 29;
        if (m_Secured != (code == 21) || (m_Verifier != NULL) != vcrypt || r.Dword() != client.ID)
            throw VNKInvalidMessage();
        if (m_Embedded && code != 29)
        {
            client.Send(120, w, 0);
            client.Send(16, w, 0);
            client.Challenged = 0;
            return;
        }
        const uint8_t *application = NULL, *encrypted = NULL;
        if (vcrypt)
        {
            application = r.Take(16);
            const char *login = r.String();
            if (strlen(login) > 32)
                throw VNKInvalidMessage();
            client.Name = login;
            encrypted = r.Take(16);
        }
        else if (code != 29)
        {
            client.Name = r.String();
            r.String();
        }
        if (r.Dword() != 0x03000000)
        {
            client.Send(123, w, 0);
            return;
        }
        if (m_Secured)
        {
            for (int i = 0; i < 4; ++i)
                if (r.Dword() != m_Application[i])
                {
                    w.Byte(4);
                    client.Send(122, w, 0);
                    return;
                }
        }
        bool multiuser = r.Remaining() != 0;
        if (multiuser && (r.Remaining() != 12 || r.Dword() != MultiuserGuid1 || r.Dword() != MultiuserGuid2 ||
                          r.Dword() != 0x10000))
        {
            client.Send(124, w, 0);
            return;
        }
        if (vcrypt && !m_Verifier->Verify(application, client.Name.CStr(), encrypted))
        {
            client.Challenged = 0;
            w.Byte(5);
            client.Send(122, w, 0);
            return;
        }
        w.Dword(client.ID);
        if (dual)
        {
            if (!client.Tcp.GetPeerAddress(client.Address) || !client.Udp.Listen(m_Host.CStr(), 0, true))
                throw VNKInvalidMessage();
            w.Word(client.Udp.GetPort());
        }
        if (multiuser)
        {
            w.Dword(MultiuserGuid1);
            w.Dword(MultiuserGuid2);
            w.Byte(1);
        }
        client.Send(dual ? 15 : 14, w, 0);
        client.Multiuser = multiuser;
        client.Ready = 1;
        if (multiuser)
        {
            VNKMessageWriter hello;
            hello.Word(1);
            client.Send(1001, hello);
        }
    }
    else if (code == 17)
        client.Send(17, w, 0);
    else if (code == 16)
        client.Tcp.Close();
}
