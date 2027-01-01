/////////////////////////////////////////////////////
/////////////////////////////////////////////////////
//
//            Connect To Server Secured
//
/////////////////////////////////////////////////////
/////////////////////////////////////////////////////
#include "CKAll.h"

#include "VSManager2.h"
#include "VSMConnectionManager2.h"

CKObjectDeclaration *FillBehaviorConnectToServerSecuredDecl();
CKERROR CreateConnectToServerSecuredProto(CKBehaviorPrototype **pproto);
int ConnectToServer(const CKBehaviorContext &behcontext);
CKERROR ConnectToServerCallBack(const CKBehaviorContext &behcontext);

CKObjectDeclaration *FillBehaviorConnectToServerSecuredDecl()
{
    CKObjectDeclaration *od = CreateCKObjectDeclaration("Connect To Server Secured");
    od->SetDescription("Connects the current composition to a server and ask for modules.");
    od->SetCategory("Network/Server");
    od->SetType(CKDLL_BEHAVIORPROTOTYPE);
    od->SetGuid(CKGUID(0x57234C44, 0x06093CED));
    od->SetAuthorGuid(VIRTOOLS_GUID);
    od->SetAuthorName("Virtools");
    od->SetVersion(0x00010000);
    od->SetCreationFunction(CreateConnectToServerSecuredProto);
    od->SetCompatibleClassId(CKCID_BEOBJECT);
    return od;
}

CKERROR CreateConnectToServerSecuredProto(CKBehaviorPrototype **pproto)
{
    CKBehaviorPrototype *proto = CreateCKBehaviorPrototype("Connect To Server Secured");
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
    proto->DeclareInParameter("Application Identifier", CKPGUID_SERVERGUID, "0,0,0,0");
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
