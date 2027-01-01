#ifndef VSMANAGER2_VSMCONNECTIONMANAGER2_H
#define VSMANAGER2_VSMCONNECTIONMANAGER2_H

#include "VSManager2.h"
#include "VxTimeProfiler.h"
#include "XNHashTable.h"

class VSMConnectionManager2 : public VSMConnection2
{
public:
    VSMConnectionManager2();
    unsigned m_ID, m_Client;
    VNKSocket m_Tcp, m_Udp;
    XArray<VSMModule2 *> m_Modules;
    typedef XNHashTable<VSMModuleConnection2 *, uint8_t> ChannelTable;
    ChannelTable m_Channels;
    struct DelayedPacket
    {
        float Time;
        VNKByteArray Data;
    };
    XClassArray<DelayedPacket> m_Delayed;
    XClassArray<XString> m_Hosts;
    XString m_Login, m_Password, m_Host;
    unsigned m_Port;
    int m_Next;
    int m_Error, m_Latency;
    enum Phase
    {
        Connecting,
        Challenge,
        Negotiating,
        CheckingUDP,
        Connected,
        Closed
    } m_Phase;
    VxTimeProfiler m_Timer, m_Last, m_Probe;
    int m_Timeout;
    bool m_Embedded, m_Secured;
    enum VCryptMode
    {
        NoVCrypt,
        VCryptTCP,
        VCryptDual
    } m_VCrypt;
    uint8_t m_Encrypted[16];
    bool SetVCrypt(VSMVCrypt &provider, bool dual, const char *password);
    VNKMessage BuildChallenge(uint32_t challenge) const;
    uint32_t m_Application[4];
    bool m_Active;
    bool m_Pinging;
    float m_Ping;
    virtual unsigned GetID() const;
    virtual unsigned GetClientID() const;
    ~VSMConnectionManager2();
    void ReleaseChannels();
    void Fail(int code);
    void SendProbe();
    unsigned m_ProbeCount;
    void TryNextHost();
    virtual bool Send(uint8_t module, uint16_t code, const VNKByteArray &body, bool reliable = true);
    void ReadControlMessage(uint16_t code, const VNKByteArray &body);
    void Process();
    size_t m_Queued;
};

inline void SetNetworkOutput(CKBehavior *b, int i, int v)
{
    b->SetOutputParameterValue(i, &v);
}
inline void SetNetworkOutput(CKBehavior *b, int i, const XString &s)
{
    b->SetOutputParameterValue(i, (void *)s.CStr(), s.Length() + 1);
}

#endif
