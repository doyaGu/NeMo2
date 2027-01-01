/////////////////////////////////////////////////////
/////////////////////////////////////////////////////
//
//                Start Embedded Server
//
/////////////////////////////////////////////////////
/////////////////////////////////////////////////////
#include "CKAll.h"

#include "VSEmbeddedManager.h"

CKObjectDeclaration *FillBehaviorStartEmbeddedServerDecl();
CKERROR CreateStartEmbeddedServerProto(CKBehaviorPrototype **pproto);
int StartEmbeddedServer(const CKBehaviorContext &behcontext);

CKObjectDeclaration *FillBehaviorStartEmbeddedServerDecl()
{
    CKObjectDeclaration *od = CreateCKObjectDeclaration("Start Embedded Server");
    od->SetDescription("Start an embedded server.");
    od->SetCategory("Network/Embedded Server");
    od->SetType(CKDLL_BEHAVIORPROTOTYPE);
    od->SetGuid(CKGUID(0x23ED233A, 0x0E0A09AF));
    od->SetAuthorGuid(VIRTOOLS_GUID);
    od->SetAuthorName("Virtools");
    od->SetVersion(0x00010000);
    od->SetCreationFunction(CreateStartEmbeddedServerProto);
    od->SetCompatibleClassId(CKCID_BEOBJECT);
    return od;
}

CKERROR CreateStartEmbeddedServerProto(CKBehaviorPrototype **pproto)
{
    CKBehaviorPrototype *proto = CreateCKBehaviorPrototype("Start Embedded Server");
    if (!proto)
        return CKERR_OUTOFMEMORY;
    proto->DeclareInput("Start");
    proto->DeclareOutput("Running");
    proto->DeclareOutput("Error");
    proto->DeclareInParameter("IP", CKPGUID_STRING);
    proto->DeclareInParameter("Port", CKPGUID_INT, "18005");
    proto->DeclareInParameter("Max. clients", CKPGUID_INT, "32");
    proto->DeclareOutParameter("ServerAddress", CKPGUID_STRING);
    proto->DeclareOutParameter("Max. clients", CKPGUID_INT, "32");

    proto->SetFlags(CK_BEHAVIORPROTOTYPE_NORMAL);
    proto->SetFunction(StartEmbeddedServer);

    *pproto = proto;
    return CK_OK;
}

int StartEmbeddedServer(const CKBehaviorContext &behcontext)
{
    CKBehavior *beh = behcontext.Behavior;
    VSEmbeddedManager *manager = VSEmbeddedManager::GetManager(behcontext.Context);
    if (!manager)
    {
        beh->ActivateInput(0, FALSE);
        beh->ActivateOutput(1);
        return CKBR_GENERICERROR;
    }

    VSServer2 &server = manager->GetServer();
    if (beh->IsInputActive(0))
    {
        beh->ActivateInput(0, FALSE);
        const char *host = (const char *)beh->GetInputParameterReadDataPtr(0);
        int port = 18005, limit = 32;
        beh->GetInputParameterValue(1, &port);
        beh->GetInputParameterValue(2, &limit);
        if (!host || !*host || port < 0 || port > 65535 || !server.Start(host, (uint16_t)port, limit))
        {
            beh->ActivateOutput(1);
            return CKBR_OK;
        }
        XString address(host);
        address << ":" << (int)server.GetPort();
        beh->SetOutputParameterValue(0, (void *)address.CStr(), address.Length() + 1);
        return CKBR_ACTIVATENEXTFRAME;
    }
    int limit = server.GetMaxClients();
    beh->SetOutputParameterValue(1, &limit);
    beh->ActivateOutput(server.Running() ? 0 : 1);

    return CKBR_OK;
}
