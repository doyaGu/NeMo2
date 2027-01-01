#ifndef VS2EMBEDDED_VSSERVER2_H
#define VS2EMBEDDED_VSSERVER2_H

#include "VNKSocket.h"
#include "XNHashTable.h"
#include "VxTimeProfiler.h"

struct VSClient2
{
    VSClient2() : ID(0), Room(0), Port(0), Ready(0), Challenged(0), Joining(0), Multiuser(false) {}
    VNKSocket Tcp, Udp;
    unsigned short ID, Room, Port;
    XString Name, Address;
    int Ready, Challenged, Joining;
    bool Multiuser;
    VxTimeProfiler Timer;
    void Send(uint16_t code, const VNKMessageWriter &message = VNKMessageWriter(), uint8_t module = 1);
    void Error(uint16_t code, uint16_t command);
};

struct VSClass2
{
    XString Name;
    VNKByteArray Sizes;
};

struct VSObject2
{
    uint16_t Type, Owner;
    XString Name;
    VNKByteArray Time;
    XClassArray<VNKByteArray> Fields;
};

struct VSSession2
{
    VSSession2() : Master(0), Limit(0), Locked(0), LongSession(false) {}
    uint16_t Master, Limit;
    int Locked;
    bool LongSession;
    XString Name, Password;
    VNKByteArray Type, Extra;
    XArray<uint16_t> Members;
    XClassArray<VSClass2> Classes;
    typedef XNHashTable<VSObject2, uint16_t> ObjectTable;
    ObjectTable Objects;
    XClassArray<XString> Messages;
    VNKByteArray Flags;
    VxTimeProfiler Timer;
};

class VSLoginVerifier2
{
public:
    virtual bool Verify(const uint8_t application[16], const char *login, const uint8_t encrypted[16]) = 0;
};

class VSServer2
{
public:
    VSServer2();
    ~VSServer2();
    bool Start(const char *host, uint16_t port, int limit, bool embedded = true);
    bool StartSecure(const char *host, uint16_t port, int limit, const char *certificate, const char *key,
                     const uint32_t application[4]);
    // The verifier must remain available until Stop().
    bool StartVCrypt(const char *host, uint16_t port, int limit, VSLoginVerifier2 &verifier);
    void Stop();
    bool Running() const { return m_Listener.Valid(); }
    uint16_t GetPort() const { return m_Listener.GetPort(); }
    int GetMaxClients() const { return m_Limit; }
    void Process();

private:
    typedef XNHashTable<VSClient2 *, uint16_t> ClientTable;
    typedef XNHashTable<VSSession2 *, uint16_t> SessionTable;
    ClientTable m_Clients;
    SessionTable m_Sessions;
    VNKSocket m_Listener, m_Discovery;
    XString m_Host;
    int m_Limit;
    uint32_t m_ClientSeed, m_SessionSeed;
    static uint16_t NextID(uint32_t &seed);
    bool m_Secured, m_Embedded;
    VSLoginVerifier2 *m_Verifier;
    uint32_t m_Application[4];

    void Receive(VSClient2 &client, const VNKMessage &message);
    void ReceiveSession(VSClient2 &client, uint16_t code, VNKMessageReader &r);
    void SendList(VSClient2 &client, VNKMessageReader &r);
    void CreateSession(VSClient2 &client, VNKMessageReader &r);
    void EnterSession(VSClient2 &client, VSSession2 &session);
    void JoinSession(VSClient2 &client, VNKMessageReader &r);
    void LeaveSession(VSClient2 &client, bool removed);
    void Broadcast(VSSession2 &session, uint16_t code, const VNKMessageWriter &w, uint16_t except = 0);
    void RelayMessage(VSClient2 &client, VSSession2 &session, uint16_t code, VNKMessageReader &r);
    void ReceiveObject(VSClient2 &client, VSSession2 &session, uint16_t code, VNKMessageReader &r);
    void SetOwner(VSSession2 &session, uint16_t id, uint16_t owner);
    void SendObject(VSClient2 &client, uint16_t id, const VSObject2 &object);
};

#endif
