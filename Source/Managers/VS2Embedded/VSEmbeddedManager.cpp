#include "VSEmbeddedManager.h"

VSEmbeddedManager::VSEmbeddedManager(CKContext *context)
    : CKBaseManager(context, VSEMBEDDED_GUID, "Embedded Server Manager")
{
    context->RegisterNewManager(this);
}

VSEmbeddedManager *VSEmbeddedManager::GetManager(CKContext *context)
{
    return (VSEmbeddedManager *)context->GetManagerByGuid(VSEMBEDDED_GUID);
}

CKDWORD VSEmbeddedManager::GetValidFunctionsMask()
{
    return CKMANAGER_FUNC_PreProcess | CKMANAGER_FUNC_PreClearAll | CKMANAGER_FUNC_OnCKEnd |
           CKMANAGER_FUNC_OnCKReset;
}

CKERROR VSEmbeddedManager::PreProcess()
{
    m_Server.Process();
    return CK_OK;
}

CKERROR VSEmbeddedManager::PreClearAll()
{
    m_Server.Stop();
    return CK_OK;
}

CKERROR VSEmbeddedManager::OnCKEnd()
{
    return PreClearAll();
}

CKERROR VSEmbeddedManager::OnCKReset()
{
    return PreClearAll();
}
