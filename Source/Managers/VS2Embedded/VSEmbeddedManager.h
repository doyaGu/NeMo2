#ifndef VS2EMBEDDED_VSEMBEDDEDMANAGER_H
#define VS2EMBEDDED_VSEMBEDDEDMANAGER_H

#include "CKAll.h"
#include "VSServer2.h"

#define VSEMBEDDED_GUID CKGUID(0x26A0693B, 0x491E21E7)

class VSEmbeddedManager : public CKBaseManager
{
public:
    explicit VSEmbeddedManager(CKContext *context);
    static VSEmbeddedManager *GetManager(CKContext *context);
    virtual CKDWORD GetValidFunctionsMask();
    virtual CKERROR PreProcess();
    virtual CKERROR PreClearAll();
    virtual CKERROR OnCKEnd();
    virtual CKERROR OnCKReset();
    VSServer2 &GetServer() { return m_Server; }

private:
    VSServer2 m_Server;
};

#endif
