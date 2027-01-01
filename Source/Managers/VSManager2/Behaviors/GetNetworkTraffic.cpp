/////////////////////////////////////////////////////
/////////////////////////////////////////////////////
//
//               Get Network Traffic
//
/////////////////////////////////////////////////////
/////////////////////////////////////////////////////
#include "CKAll.h"

#include "VSManager2.h"
#include "VSMConnectionManager2.h"

CKObjectDeclaration *FillBehaviorGetNetworkTrafficDecl();
CKERROR CreateGetNetworkTrafficProto(CKBehaviorPrototype **pproto);
int GetNetworkTraffic(const CKBehaviorContext &behcontext);

CKObjectDeclaration *FillBehaviorGetNetworkTrafficDecl()
{
    CKObjectDeclaration *od = CreateCKObjectDeclaration("Get Network Traffic");
    od->SetDescription("Get Network Traffic.");
    od->SetCategory("Network/Server");
    od->SetType(CKDLL_BEHAVIORPROTOTYPE);
    od->SetGuid(CKGUID(0x624F61C3, 0x47240C98));
    od->SetAuthorGuid(VIRTOOLS_GUID);
    od->SetAuthorName("Virtools");
    od->SetVersion(0x00010000);
    od->SetCreationFunction(CreateGetNetworkTrafficProto);
    od->SetCompatibleClassId(CKCID_BEOBJECT);
    return od;
}

CKERROR CreateGetNetworkTrafficProto(CKBehaviorPrototype **pproto)
{
    CKBehaviorPrototype *proto = CreateCKBehaviorPrototype("Get Network Traffic");
    if (!proto)
        return CKERR_OUTOFMEMORY;
    proto->DeclareInput("In");
    proto->DeclareOutput("Out");
    proto->DeclareInParameter("Connection ID", CKPGUID_INT);
    proto->DeclareOutParameter("Data Sent", CKPGUID_INT);
    proto->DeclareOutParameter("Data Received", CKPGUID_INT);

    proto->SetFlags(CK_BEHAVIORPROTOTYPE_NORMAL);
    proto->SetFunction(GetNetworkTraffic);

    *pproto = proto;
    return CK_OK;
}

int GetNetworkTraffic(const CKBehaviorContext &behcontext)
{
    CKBehavior *beh = behcontext.Behavior;
    beh->ActivateInput(0, FALSE);
    unsigned connectionID = 0;
    beh->GetInputParameterValue(0, &connectionID);
    VSManager2 *manager = VSManager2::GetManager(behcontext.Context);
    VSMConnectionManager2 *connection = manager ? manager->GetConnectionManager(connectionID) : NULL;
    SetNetworkOutput(beh, 0, connection ? int(connection->m_Tcp.sent + connection->m_Udp.sent) : 0);
    SetNetworkOutput(beh, 1, connection ? int(connection->m_Tcp.received + connection->m_Udp.received) : 0);
    beh->ActivateOutput(0);
    return CKBR_OK;
}
