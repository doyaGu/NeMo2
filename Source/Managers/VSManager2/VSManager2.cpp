#include "CKAll.h"

#include "VSManager2.h"
#include "VSMConnectionManager2.h"

VSManager2::VSManager2(CKContext *context)
    : CKBaseManager(context, VSMANAGER_GUID, "Network Manager"), m_NextID(1), m_VCrypt(NULL), m_Dual(true)
{
    context->RegisterNewManager(this);
}

VSManager2 *VSManager2::GetManager(CKContext *context)
{
    return (VSManager2 *)context->GetManagerByGuid(VSMANAGER_GUID);
}

int VSManager2::RegisterModule(VSMModule2 *module)
{
    if (!module)
        return 0;
    int slot = m_Modules.Size();
    for (int i = 0; i < m_Modules.Size(); ++i)
    {
        if (!m_Modules[i])
            slot = i;
        else if (m_Modules[i]->GetGuid() == module->GetGuid())
            return i + 1;
    }
    if (slot == m_Modules.Size())
        m_Modules.PushBack(module);
    else
        m_Modules[slot] = module;
    UpdateModuleEnum();
    return slot + 1;
}

void VSManager2::UpdateModuleEnum()
{
    XString entries;
    for (int i = 0; i < m_Modules.Size(); ++i)
    {
        if (!m_Modules[i])
            continue;
        if (entries.Length())
            entries << ",";
        entries << m_Modules[i]->GetName() << "=" << (i + 1);
    }
    if (!entries.Length())
        entries = "None=0";
    m_Context->GetParameterManager()->ChangeEnumDeclaration(CKPGUID_NETWORKMODULE, entries.Str());
}

void VSManager2::UnregisterModule(VSMModule2 *module)
{
    for (int i = m_Connections.Size() - 1; i >= 0; --i)
    {
        VSMConnectionManager2 *connection = m_Connections[i];
        if (connection->m_Modules.Find(module) != connection->m_Modules.End())
        {
            delete connection;
            m_Connections.RemoveAt(i);
        }
    }
    for (int i = 0; i < m_Modules.Size(); ++i)
        if (m_Modules[i] == module)
            m_Modules[i] = NULL;
    UpdateModuleEnum();
}

VSMModule2 *VSManager2::GetModuleByEnum(int value) const
{
    return value > 0 && value <= m_Modules.Size() ? m_Modules[value - 1] : NULL;
}

unsigned VSManager2::CreateConnectionManager(VSMConnectionManager2 *connection)
{
    connection->m_ID = m_NextID++;
    m_Connections.PushBack(connection);
    return connection->GetID();
}

VSMConnectionManager2 *VSManager2::GetConnectionManager(unsigned id)
{
    for (int i = 0; i < m_Connections.Size(); ++i)
        if (m_Connections[i]->GetID() == id)
            return m_Connections[i];
    return NULL;
}

void VSManager2::DisconnectConnectionManager(unsigned id)
{
    VSMConnectionManager2 *connection = GetConnectionManager(id);
    if (!connection)
        return;
    if (connection->m_Phase == VSMConnectionManager2::Connected)
    {
        connection->Send(0, 16, VNKByteArray());
        connection->m_Tcp.Flush();
    }
    m_Connections.Remove(m_Connections.Find(connection));
    delete connection;
}

CKDWORD VSManager2::GetValidFunctionsMask()
{
    return CKMANAGER_FUNC_PreProcess | CKMANAGER_FUNC_PreClearAll | CKMANAGER_FUNC_OnCKEnd |
           CKMANAGER_FUNC_OnCKReset;
}

CKERROR VSManager2::PreProcess()
{
    for (int i = m_Connections.Size() - 1; i >= 0; --i)
    {
        VSMConnectionManager2 *connection = m_Connections[i];
        connection->Process();
        // A pending Connect To Server must still read its failure code.
        if (connection->m_Active && connection->m_Phase == VSMConnectionManager2::Closed)
        {
            delete connection;
            m_Connections.RemoveAt(i);
        }
    }
    return CK_OK;
}

CKERROR VSManager2::PreClearAll()
{
    for (int i = 0; i < m_Connections.Size(); ++i)
        delete m_Connections[i];
    m_Connections.Clear();
    m_Discovery.Close();
    return CK_OK;
}

CKERROR VSManager2::OnCKEnd()
{
    return PreClearAll();
}

CKERROR VSManager2::OnCKReset()
{
    return PreClearAll();
}
