#ifndef VSMANAGER2_VSMANAGER2_H
#define VSMANAGER2_VSMANAGER2_H

#include "CKAll.h"
#include "VNKSocket.h"
#include "VSMVCrypt.h"
#include "XClassArray.h"

#define VSMANAGER_GUID CKGUID(0x09BF5763, 0x63575CEC)
#define CKPGUID_SERVERGUID CKGUID(0x7D8B49DA, 0x70543E08)
#define CKPGUID_NETWORKMODULE CKGUID(0x296C5435, 0x228955C0)
#define CKPGUID_NETWORKERROR CKGUID(0x4C677BD0, 0x190A2FF3)

class VSMConnection2
{
public:
    virtual unsigned GetID() const = 0;
    virtual unsigned GetClientID() const = 0;
    virtual bool Send(uint8_t module, uint16_t code, const VNKByteArray &body, bool reliable = true) = 0;
};

class VSMModuleConnection2
{
public:
    virtual void Receive(uint16_t code, const VNKByteArray &data) = 0;
    virtual void Process() = 0;
    virtual void Release() = 0;
};

class VSMModule2
{
public:
    virtual ~VSMModule2() {}
    virtual CKGUID GetGuid() const = 0;
    virtual const char *GetName() const = 0;
    virtual unsigned GetVersion() const = 0;
    virtual VSMModuleConnection2 *Open(VSMConnection2 &connection, uint8_t number) = 0;
};

class VSMConnectionManager2;
class VSManager2 : public CKBaseManager
{
public:
    explicit VSManager2(CKContext *context);
    static VSManager2 *GetManager(CKContext *context);
    virtual int RegisterModule(VSMModule2 *module);
    virtual void UnregisterModule(VSMModule2 *module);
    virtual int Connect(const CKBehaviorContext &behcontext, CKBOOL embedded);
    VSMModule2 *GetModuleByEnum(int value) const;
    unsigned CreateConnectionManager(VSMConnectionManager2 *connection);
    VSMConnectionManager2 *GetConnectionManager(unsigned id);
    void DisconnectConnectionManager(unsigned id);
    VNKSocket &GetDiscoverySocket() { return m_Discovery; }
    // Explicit opt-in. Without a provider secured connections require TLS.
    void SetVCrypt(VSMVCrypt *provider, bool dual = true)
    {
        m_VCrypt = provider;
        m_Dual = dual;
    }
    virtual CKDWORD GetValidFunctionsMask();
    virtual CKERROR PreProcess();
    virtual CKERROR PreClearAll();
    virtual CKERROR OnCKEnd();
    virtual CKERROR OnCKReset();

private:
    void UpdateModuleEnum();
    XArray<VSMConnectionManager2 *> m_Connections;
    XArray<VSMModule2 *> m_Modules;
    unsigned m_NextID;
    VNKSocket m_Discovery;
    VSMVCrypt *m_VCrypt;
    bool m_Dual;
};

#endif
