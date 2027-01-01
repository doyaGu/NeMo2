/////////////////////////////////////////////////////
/////////////////////////////////////////////////////
//
//                Connect To Server
//
/////////////////////////////////////////////////////
/////////////////////////////////////////////////////
#include "CKAll.h"

#include "VSManager2.h"
#include "VSMConnectionManager2.h"

CKObjectDeclaration *FillBehaviorConnectToServerDecl();
CKERROR CreateConnectToServerProto(CKBehaviorPrototype **pproto);
int ConnectToServer(const CKBehaviorContext &behcontext);
CKERROR ConnectToServerCallBack(const CKBehaviorContext &behcontext);

CKObjectDeclaration *FillBehaviorConnectToServerDecl()
{
    CKObjectDeclaration *od = CreateCKObjectDeclaration("Connect To Server");
    od->SetDescription("Connects the current composition to a server and ask for modules.");
    od->SetCategory("Network/Server");
    od->SetType(CKDLL_BEHAVIORPROTOTYPE);
    od->SetGuid(CKGUID(0x5021277F, 0x0C7006AB));
    od->SetAuthorGuid(VIRTOOLS_GUID);
    od->SetAuthorName("Virtools");
    od->SetVersion(0x00010000);
    od->SetCreationFunction(CreateConnectToServerProto);
    od->SetCompatibleClassId(CKCID_BEOBJECT);
    return od;
}

CKERROR CreateConnectToServerProto(CKBehaviorPrototype **pproto)
{
    CKBehaviorPrototype *proto = CreateCKBehaviorPrototype("Connect To Server");
    if (!proto)
        return CKERR_OUTOFMEMORY;
    proto->DeclareInput("Connect");
    proto->DeclareOutput("Connected");
    proto->DeclareOutput("Waiting For Answer");
    proto->DeclareOutput("Timeout");
    proto->DeclareOutput("Error");
    proto->DeclareOutput("Connection In Use");
    proto->DeclareInParameter("Hosts", CKPGUID_DATAARRAY);
    proto->DeclareInParameter("Modules", CKPGUID_DATAARRAY);
    proto->DeclareInParameter("Login", CKPGUID_STRING, "Player");
    proto->DeclareInParameter("Password", CKPGUID_STRING, "Player");
    proto->DeclareOutParameter("Connection ID", CKPGUID_INT, "0");
    proto->DeclareOutParameter("Host", CKPGUID_STRING);
    proto->DeclareOutParameter("Port", CKPGUID_INT);
    proto->DeclareOutParameter("Error", CKPGUID_NETWORKERROR, "0");
    proto->DeclareOutParameter("Client ID", CKPGUID_INT, "0");
    proto->DeclareSetting("Connection Timeout", CKPGUID_INT, "10000");

    proto->SetFlags(CK_BEHAVIORPROTOTYPE_NORMAL);
    proto->SetFunction(ConnectToServer);
    proto->SetBehaviorCallbackFct(ConnectToServerCallBack);

    *pproto = proto;
    return CK_OK;
}

static const char *GetLoginField(CKBehavior *beh, int i)
{
    const char *p = (const char *)beh->GetInputParameterReadDataPtr(i);
    return p ? p : "";
}

static int ConnectionError(CKBehavior *beh, int error)
{
    SetNetworkOutput(beh, 0, 0);
    SetNetworkOutput(beh, 4, 0);
    SetNetworkOutput(beh, 3, error);
    beh->ActivateOutput(error == 16 ? 2 : 3);
    return CKBR_OK;
}
CKERROR ConnectToServerCallBack(const CKBehaviorContext &behcontext)
{
    if (behcontext.CallbackMessage == CKM_BEHAVIORRESET || behcontext.CallbackMessage == CKM_BEHAVIORLOAD ||
        behcontext.CallbackMessage == CKM_BEHAVIORATTACH)
    {
        CKBehavior *beh = behcontext.Behavior;
        SetNetworkOutput(beh, 0, 0);
        SetNetworkOutput(beh, 1, XString());
        SetNetworkOutput(beh, 2, 0);
        SetNetworkOutput(beh, 3, 0);
        SetNetworkOutput(beh, 4, 0);
    }
    return CK_OK;
}

int ConnectToServer(const CKBehaviorContext &behcontext)
{
    CKBehavior *beh = behcontext.Behavior;
    VSManager2 *manager = VSManager2::GetManager(behcontext.Context);
    if (!manager)
    {
        ConnectionError(beh, 1);
        return CKBR_GENERICERROR;
    }
    return manager->Connect(behcontext, FALSE);
}

int VSManager2::Connect(const CKBehaviorContext &behcontext, CKBOOL embedded)
{
    CKBehavior *beh = behcontext.Behavior;
    unsigned id = 0;
    beh->GetOutputParameterValue(0, &id);
    VSMConnectionManager2 *current = GetConnectionManager(id);
    if (current && current->m_Phase < VSMConnectionManager2::Connected)
        return CKBR_ACTIVATENEXTFRAME;
    if (beh->IsInputActive(0))
    {
        beh->ActivateInput(0, FALSE);
        if (current && current->m_Phase == VSMConnectionManager2::Connected)
        {
            beh->ActivateOutput(4);
            return CKBR_OK;
        }
        if (current)
            DisconnectConnectionManager(id);
        XArray<VSMModule2 *> requested;
        XClassArray<XString> addresses;
        if (embedded)
        {
            const char *host = GetLoginField(beh, 0);
            if (!*host)
                return ConnectionError(beh, 4);
            addresses.PushBack(XString(host));
            for (int i = 0; i < m_Modules.Size(); ++i)
                if (m_Modules[i] && m_Modules[i]->GetGuid() == CKGUID(0x3D6445EB, 0x15AD5B78))
                    requested.PushBack(m_Modules[i]);
            if (!requested.Size())
                return ConnectionError(beh, 9);
        }
        else
        {
            CKDataArray *hosts = (CKDataArray *)beh->GetInputParameterObject(0);
            CKDataArray *modules = (CKDataArray *)beh->GetInputParameterObject(1);
            if (!hosts || !hosts->GetRowCount() || !hosts->GetColumnCount() ||
                hosts->GetColumnType(0) != CKARRAYTYPE_STRING)
                return ConnectionError(beh, 4);
            if (!modules || !modules->GetRowCount() || !modules->GetColumnCount() ||
                modules->GetColumnType(0) != CKARRAYTYPE_PARAMETER ||
                modules->GetColumnParameterGuid(0) != CKPGUID_NETWORKMODULE)
                return ConnectionError(beh, 9);
            for (int i = 0; i < modules->GetRowCount(); ++i)
            {
                int key = 0;
                modules->GetElementValue(i, 0, &key);
                VSMModule2 *module = GetModuleByEnum(key);
                if (!module)
                    return ConnectionError(beh, 9);
                if (requested.Find(module) != requested.End())
                    return ConnectionError(beh, 9);
                requested.PushBack(module);
            }

            for (int i = 0; i < hosts->GetRowCount(); ++i)
            {
                char *s = NULL;
                hosts->GetElementValue(i, 0, &s);
                if (s)
                    addresses.PushBack(XString(s));
            }
        }
        VSMConnectionManager2 *connection = new VSMConnectionManager2;
        connection->m_Modules = requested;
        connection->m_Hosts = addresses;
        int timeout = 10000;
        beh->GetLocalParameterValue(0, &timeout);
        connection->m_Embedded = embedded != FALSE;
        connection->m_Secured = beh->GetInputParameterCount() == 5;
        if (connection->m_Secured)
            beh->GetInputParameterValue(2, connection->m_Application);
        connection->m_Login = embedded ? "" : GetLoginField(beh, connection->m_Secured ? 3 : 2);
        const char *password = embedded ? "" : GetLoginField(beh, connection->m_Secured ? 4 : 3);
        if (connection->m_Secured && m_VCrypt)
        {
            if (!connection->SetVCrypt(*m_VCrypt, m_Dual, password))
            {
                delete connection;
                return ConnectionError(beh, 14);
            }
        }
        else
            connection->m_Password = password;
        connection->m_Timeout = timeout;
        connection->TryNextHost();
        if (connection->m_Error)
        {
            int error = connection->m_Error;
            delete connection;
            return ConnectionError(beh, error);
        }
        id = CreateConnectionManager(connection);
        SetNetworkOutput(beh, 0, id);
        SetNetworkOutput(beh, 3, 0);
        beh->ActivateOutput(1);
        return CKBR_ACTIVATENEXTFRAME;
    }
    if (!current)
        return CKBR_OK;
    if (current->m_Error)
    {
        int e = current->m_Error;
        DisconnectConnectionManager(id);
        return ConnectionError(beh, e);
    }
    SetNetworkOutput(beh, 1, current->m_Host);
    SetNetworkOutput(beh, 2, current->m_Port);
    SetNetworkOutput(beh, 4, current->m_Client);
    beh->ActivateOutput(0);
    return CKBR_OK;
}
