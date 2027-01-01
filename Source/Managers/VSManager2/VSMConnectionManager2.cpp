#include "CKAll.h"

#include "VSManager2.h"
#include "VSMConnectionManager2.h"

#include <cstdlib>

#ifdef VSM_VCRYPT
#include "VCrypt.h"
#include <openssl/crypto.h>
#endif

VSMConnectionManager2::VSMConnectionManager2()
    : m_ID(0), m_Client(0), m_Port(0), m_Next(0), m_Error(0), m_Latency(0), m_Phase(Connecting), m_Timeout(10000),
      m_Embedded(false), m_Secured(false), m_VCrypt(NoVCrypt), m_Active(false), m_Pinging(false), m_Ping(-1.0f),
      m_ProbeCount(0), m_Queued(0)
{
    memset(m_Application, 0, sizeof(m_Application));
    memset(m_Encrypted, 0, sizeof(m_Encrypted));
}

unsigned VSMConnectionManager2::GetID() const
{
    return m_ID;
}

unsigned VSMConnectionManager2::GetClientID() const
{
    return m_Client;
}

VSMConnectionManager2::~VSMConnectionManager2()
{
    ReleaseChannels();
}

void VSMConnectionManager2::ReleaseChannels()
{
    for (ChannelTable::Iterator it = m_Channels.Begin(); it != m_Channels.End(); ++it)
        (*it)->Release();
    m_Channels.Clear();
}

void VSMConnectionManager2::Fail(int code)
{
    ReleaseChannels();
    m_Phase = Closed;
    m_Error = code;
    m_Tcp.Close();
    m_Udp.Close();
}

void VSMConnectionManager2::TryNextHost()
{
    m_Tcp.Close();
    m_Udp.Close();
    while (m_Next < m_Hosts.Size())
    {
        const char *endpoint = m_Hosts[m_Next++].CStr();
        const char *pos = strrchr(endpoint, ':');
        if (!pos || pos == endpoint)
            continue;
        char *end = NULL;
        long number = strtol(pos + 1, &end, 10);
        if (*end || number <= 0 || number > 65535)
            continue;
        m_Host = XString(endpoint, int(pos - endpoint));
        m_Port = unsigned(number);
        if (m_Tcp.Connect(m_Host.CStr(), uint16_t(m_Port)) &&
            (!m_Secured || m_VCrypt != NoVCrypt || m_Tcp.StartTLS(m_Host.CStr())))
        {
            m_Phase = Connecting;
            return;
        }
    }
    Fail(6);
}

bool VSMConnectionManager2::Send(uint8_t module, uint16_t code, const VNKByteArray &body, bool reliable)
{
    if (!m_Tcp.Valid() || body.Size() > VNK_MAX_PACKET_SIZE - 11)
        return false;
    VNKByteArray p = VNKWritePacket(VNKMessage(module, code, body));
    if (!reliable && m_Udp.Valid() && p.Size() <= 1400)
        return m_Udp.Send(p);
    return m_Tcp.Send(p);
}

bool VSMConnectionManager2::SetVCrypt(VSMVCrypt &provider, bool dual, const char *password)
{
#ifdef VSM_VCRYPT
    VNKMessageWriter application;
    for (int i = 0; i < 4; ++i)
        application.Dword(m_Application[i]);
    uint8_t key[16] = {};
    if (!provider.GetApplicationKey(application.data.Begin(), key))
    {
        OPENSSL_cleanse(key, sizeof(key));
        return false;
    }
    VCrypt *cipher = VCrypt::CreateVCrypt(VCrypt::Rijndael);
    if (cipher)
        cipher->SetKey((const char *)key);
    OPENSSL_cleanse(key, sizeof(key));
    if (!cipher)
        return false;

    char block[16] = {};
    for (int i = 0; i < 15 && password && password[i]; ++i)
        block[i] = password[i];
    int size = 0;
    char *encrypted = cipher->BlockEncrypt(block, sizeof(block), &size);
    OPENSSL_cleanse(block, sizeof(block));
    VCrypt::DeleteVCrypt(cipher);
    bool ok = encrypted && size == sizeof(m_Encrypted);
    if (ok)
        memcpy(m_Encrypted, encrypted, sizeof(m_Encrypted));
    VCrypt::DeleteVCryptBuffer(encrypted);
    if (!ok)
        return false;
    if (m_Login.Length() > 32)
        m_Login = XString(m_Login.CStr(), 32);
    m_VCrypt = dual ? VCryptDual : VCryptTCP;
    m_Secured = true;
    return true;
#else
    return false;
#endif
}

VNKMessage VSMConnectionManager2::BuildChallenge(uint32_t challenge) const
{
    VNKMessageWriter w;
    w.Dword(challenge);
    uint16_t code = 29;
    if (m_VCrypt != NoVCrypt)
    {
        code = m_VCrypt == VCryptDual ? 28 : 27;
        for (int i = 0; i < 4; ++i)
            w.Dword(m_Application[i]);
        w.String(m_Login.CStr());
        w.Write(m_Encrypted, 16);
    }
    else if (!m_Embedded)
    {
        code = m_Secured ? 21 : 22;
        w.String(m_Login.CStr());
        w.String(m_Password.CStr());
    }
    w.Dword(0x03000000);
    if (code == 21)
        for (int i = 0; i < 4; ++i)
            w.Dword(m_Application[i]);
    for (int i = 0; i < m_Modules.Size(); ++i)
    {
        VSMModule2 *m = m_Modules[i];
        CKGUID guid = m->GetGuid();
        w.Dword(guid.d1);
        w.Dword(guid.d2);
        w.Dword(m->GetVersion());
    }
    return VNKMessage(0, code, w.data);
}

void VSMConnectionManager2::ReadControlMessage(uint16_t code, const VNKByteArray &body)
{
    VNKMessageReader r(body);
    if (code == 20 && m_Phase == Challenge)
    {
        VNKMessage response = BuildChallenge(r.Dword());
        m_Password = "";
        if (!Send(0, response.code, response.body))
        {
            Fail(6);
            return;
        }
        m_Phase = Negotiating;
    }
    else if ((code == 14 || code == 15) && m_Phase == Negotiating)
    {
        if (m_Secured && code != (m_VCrypt == VCryptDual ? 15 : 14))
            throw VNKInvalidMessage();
        m_Client = r.Dword();
        if (code == 15)
        {
            if (!m_Udp.Connect(m_Host.CStr(), r.Word(), true))
            {
                Fail(6);
                return;
            }
            m_ProbeCount = 0;
            SendProbe();
        }
        XArray<VSMModule2 *> remaining = m_Modules;
        while (r.Remaining())
        {
            uint32_t lo = r.Dword();
            uint32_t hi = r.Dword();
            uint8_t number = r.Byte();
            int index = 0;
            while (index < remaining.Size() && remaining[index]->GetGuid() != CKGUID(lo, hi))
                ++index;
            if (index == remaining.Size() || !number || m_Channels.IsHere(number))
                throw VNKInvalidMessage();
            VSMModuleConnection2 *channel = remaining[index]->Open(*this, number);
            if (!channel)
                throw VNKInvalidMessage();
            m_Channels[number] = channel;
            remaining.RemoveAt(index);
        }
        if (remaining.Size())
        {
            Fail(9);
            return;
        }
        m_Active = code == 14;
        m_Phase = m_Active ? Connected : CheckingUDP;
        m_Last.Reset();
    }
    else if (code == 17 && m_Pinging)
    {
        m_Ping = m_Probe.Current();
        m_Pinging = false;
    }
    else if (code == 122)
    {
        static const int errors[] = {6, 11, 12, 10, 14, 15};
        unsigned reason = r.Byte();
        Fail(reason < 6 ? errors[reason] : 6);
    }
    else if (code == 16 || code >= 120)
        Fail(code == 121 ? 8 : code == 123 ? 7 : code == 124 ? 9 : 6);
}

void VSMConnectionManager2::SendProbe()
{
    ++m_ProbeCount;
    m_Probe.Reset();
    m_Udp.Send(VNKWritePacket(VNKMessage(0, 17, VNKByteArray())));
}

void VSMConnectionManager2::Process()
{
    if (m_Phase == Closed)
        return;
    float now = m_Timer.Current();
    if (m_Phase != Connected && now >= m_Timeout)
    {
        Fail(16);
        return;
    }
    if (m_Phase == Connecting)
    {
        if (!m_Tcp.Connected())
        {
            if (!m_Tcp.Valid())
                TryNextHost();
            return;
        }
        Send(0, 18, VNKByteArray());
        m_Phase = Challenge;
    }
    XClassArray<VNKByteArray> p;
    if (!m_Tcp.Poll(p))
    {
        if (m_Phase == Challenge)
            TryNextHost();
        else
            Fail(6);
        return;
    }
    int reliablePackets = p.Size();
    if (m_Udp.Valid() && !m_Udp.Poll(p))
    {
        Fail(6);
        return;
    }
    if (m_Phase == CheckingUDP)
    {
        if (p.Size() > reliablePackets &&
            VNKEqualBuffers(p[reliablePackets], VNKWritePacket(VNKMessage(0, 17, VNKByteArray()))))
        {
            m_Active = true;
            m_Phase = Connected;
        }
        else if (m_Probe.Current() >= 100.0f)
        {
            if (m_ProbeCount >= 10)
            {
                Fail(6);
                return;
            }
            SendProbe();
        }
    }
    for (int i = 0; i < p.Size(); ++i)
    {
        if (m_Delayed.Size() >= 4096 || m_Queued + p[i].Size() > 4 * VNK_MAX_PACKET_SIZE)
        {
            Fail(6);
            return;
        }
        m_Queued += p[i].Size();
        DelayedPacket packet;
        packet.Time = now + m_Latency;
        packet.Data = p[i];
        m_Delayed.PushBack(packet);
    }
    try
    {
        while (m_Delayed.Size() && m_Delayed[0].Time <= now)
        {
            const VNKByteArray &packet = m_Delayed[0].Data;
            XClassArray<VNKMessage> messages = VNKReadPacket(packet);
            for (int i = 0; i < messages.Size(); ++i)
            {
                const VNKMessage &m = messages[i];
                if (!m.module)
                    ReadControlMessage(m.code, m.body);
                else if (m_Channels.IsHere(m.module))
                    m_Channels[m.module]->Receive(m.code, m.body);
                if (m_Phase == Closed)
                    return;
            }
            m_Queued -= packet.Size();
            m_Delayed.PopFront();
        }
        if (m_Phase == Connected)
        {
            if (m_Last.Current() >= 5000.0f)
            {
                Send(0, 23, VNKByteArray());
                m_Last.Reset();
            }
            for (ChannelTable::Iterator it = m_Channels.Begin(); it != m_Channels.End(); ++it)
                (*it)->Process();
        }
    }
    catch (const VNKInvalidMessage &)
    {
        Fail(6);
    }
}
