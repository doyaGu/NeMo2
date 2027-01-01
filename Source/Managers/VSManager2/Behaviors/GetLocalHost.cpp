/////////////////////////////////////////////////////
/////////////////////////////////////////////////////
//
//                  Get Local Host
//
/////////////////////////////////////////////////////
/////////////////////////////////////////////////////
#include "CKAll.h"

#include "VSManager2.h"
#include "VSMConnectionManager2.h"

CKObjectDeclaration *FillBehaviorGetLocalHostDecl();
CKERROR CreateGetLocalHostProto(CKBehaviorPrototype **pproto);
int GetLocalHost(const CKBehaviorContext &behcontext);

CKObjectDeclaration *FillBehaviorGetLocalHostDecl()
{
    CKObjectDeclaration *od = CreateCKObjectDeclaration("Get Local Host");
    od->SetDescription("Retrieve the name and the IP of the local computer.");
    od->SetCategory("Network/Server");
    od->SetType(CKDLL_BEHAVIORPROTOTYPE);
    od->SetGuid(CKGUID(0x48A826DF, 0x5483419D));
    od->SetAuthorGuid(VIRTOOLS_GUID);
    od->SetAuthorName("Virtools");
    od->SetVersion(0x00010000);
    od->SetCreationFunction(CreateGetLocalHostProto);
    od->SetCompatibleClassId(CKCID_BEOBJECT);
    return od;
}

CKERROR CreateGetLocalHostProto(CKBehaviorPrototype **pproto)
{
    CKBehaviorPrototype *proto = CreateCKBehaviorPrototype("Get Local Host");
    if (!proto)
        return CKERR_OUTOFMEMORY;
    proto->DeclareInput("In");
    proto->DeclareOutput("Out");
    proto->DeclareOutput("Error");
    proto->DeclareOutParameter("Host Name", CKPGUID_STRING);
    proto->DeclareOutParameter("Host IP", CKPGUID_STRING);

    proto->SetFlags(CK_BEHAVIORPROTOTYPE_NORMAL);
    proto->SetFunction(GetLocalHost);

    *pproto = proto;
    return CK_OK;
}

int GetLocalHost(const CKBehaviorContext &behcontext)
{
    CKBehavior *beh = behcontext.Behavior;
    beh->ActivateInput(0, FALSE);
    XString name, ip;
    if (!VNKGetLocalHost(name, ip))
        beh->ActivateOutput(1);
    else
    {
        SetNetworkOutput(beh, 0, name.CStr());
        SetNetworkOutput(beh, 1, ip.CStr());
        beh->ActivateOutput(0);
    }
    return CKBR_OK;
}
