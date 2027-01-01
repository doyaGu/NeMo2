/////////////////////////////////////////////////////
/////////////////////////////////////////////////////
//
//                 Simulate Latency
//
/////////////////////////////////////////////////////
/////////////////////////////////////////////////////
#include "CKAll.h"

#include "VSManager2.h"
#include "VSMConnectionManager2.h"

#include <algorithm>

CKObjectDeclaration *FillBehaviorSimulateLatencyDecl();
CKERROR CreateSimulateLatencyProto(CKBehaviorPrototype **pproto);
int SimulateLatency(const CKBehaviorContext &behcontext);

CKObjectDeclaration *FillBehaviorSimulateLatencyDecl()
{
    CKObjectDeclaration *od = CreateCKObjectDeclaration("Simulate Latency");
    od->SetDescription("Simulates network latency");
    od->SetCategory("Network/Server");
    od->SetType(CKDLL_BEHAVIORPROTOTYPE);
    od->SetGuid(CKGUID(0x447F291F, 0x485C0196));
    od->SetAuthorGuid(VIRTOOLS_GUID);
    od->SetAuthorName("Virtools");
    od->SetVersion(0x00010000);
    od->SetCreationFunction(CreateSimulateLatencyProto);
    od->SetCompatibleClassId(CKCID_BEOBJECT);
    return od;
}

CKERROR CreateSimulateLatencyProto(CKBehaviorPrototype **pproto)
{
    CKBehaviorPrototype *proto = CreateCKBehaviorPrototype("Simulate Latency");
    if (!proto)
        return CKERR_OUTOFMEMORY;
    proto->DeclareInput("In");
    proto->DeclareOutput("Out");
    proto->DeclareInParameter("Connection ID", CKPGUID_INT);
    proto->DeclareInParameter("Latency", CKPGUID_TIME);

    proto->SetFlags(CK_BEHAVIORPROTOTYPE_NORMAL);
    proto->SetFunction(SimulateLatency);

    *pproto = proto;
    return CK_OK;
}

int SimulateLatency(const CKBehaviorContext &behcontext)
{
    CKBehavior *beh = behcontext.Behavior;
    beh->ActivateInput(0, FALSE);
    unsigned connectionID = 0;
    beh->GetInputParameterValue(0, &connectionID);
    VSManager2 *manager = VSManager2::GetManager(behcontext.Context);
    VSMConnectionManager2 *connection = manager ? manager->GetConnectionManager(connectionID) : NULL;
    float delay = 0;
    beh->GetInputParameterValue(1, &delay);
    if (connection)
        connection->m_Latency = delay > 0 ? int(std::min(delay, 60000.f)) : 0;
    beh->ActivateOutput(0);
    return CKBR_OK;
}
