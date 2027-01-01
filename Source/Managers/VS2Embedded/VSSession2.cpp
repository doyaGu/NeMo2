#include "VSServer2.h"

void VSServer2::Broadcast(VSSession2 &session, uint16_t code, const VNKMessageWriter &w, uint16_t except)
{
    for (int i = 0; i < session.Members.Size(); ++i)
        if (session.Members[i] != except)
            m_Clients[session.Members[i]]->Send(code, w);
}

void VSServer2::LeaveSession(VSClient2 &client, bool removed)
{
    if (!client.Room)
        return;
    uint16_t id = client.Room;
    VSSession2 &session = *m_Sessions[id];
    if (session.Master == client.ID)
    {
        for (int i = 0; i < session.Members.Size(); ++i)
        {
            VSClient2 *member = m_Clients[session.Members[i]];
            member->Room = 0;
            member->Send(1203);
        }
        for (ClientTable::Iterator it = m_Clients.Begin(); it != m_Clients.End(); ++it)
            if ((*it)->Room == id && (*it)->Joining == 1104)
            {
                (*it)->Room = 0;
                (*it)->Joining = 0;
                (*it)->Error(1304, 1104);
            }
        delete &session;
        m_Sessions.Remove(id);
        return;
    }
    if (client.Joining)
    {
        client.Room = 0;
        client.Joining = 0;
        return;
    }
    session.Members.Remove(client.ID);
    client.Room = 0;
    VNKMessageWriter reason;
    reason.Byte(removed);
    client.Send(1204, reason);
    VNKMessageWriter outgoing;
    outgoing.Byte(2);
    outgoing.Word(client.ID);
    Broadcast(session, 1003, outgoing);
    for (VSSession2::ObjectTable::Iterator it = session.Objects.Begin(); it != session.Objects.End(); ++it)
        if ((*it).Owner == client.ID)
            SetOwner(session, it.GetKey(), 0);
}

static void WriteClasses(VNKMessageWriter &w, const VSSession2 &session)
{
    for (int i = 0; i < session.Classes.Size(); ++i)
    {
        w.String(session.Classes[i].Name.CStr());
        w.Word(i + 1);
    }
}

void VSServer2::JoinSession(VSClient2 &client, VNKMessageReader &r)
{
    uint16_t id = r.Word();
    XString name = r.String();
    XString pass = r.Remaining() ? r.String() : "";
    if (!m_Sessions.IsHere(id))
        return client.Error(1304, 1104);
    VSSession2 &session = *m_Sessions[id];
    if (session.Locked)
        return client.Error(1309, 1104);
    if (session.Members.Size() >= session.Limit)
        return client.Error(1302, 1104);
    if (session.Password != pass)
        return client.Error(pass.Length() ? 1308 : 1307, 1104);
    client.Name = name;
    client.Room = id;
    client.Joining = 1104;
}

void VSServer2::EnterSession(VSClient2 &client, VSSession2 &session)
{
    int command = client.Joining;
    client.Joining = 0;
    if (command == 1103)
    {
        VNKMessageWriter created;
        created.Word(client.Room);
        created.Word(session.Limit);
        WriteClasses(created, session);
        client.Send(1201, created);
        return;
    }
    if (command != 1104)
        return;
    if (session.Locked || session.Members.Size() >= session.Limit)
    {
        client.Room = 0;
        return client.Error(session.Locked ? 1309 : 1302, 1104);
    }
    VNKMessageWriter w;
    w.Word(session.Master);
    w.Byte(session.LongSession);
    w.Block(session.Extra);
    WriteClasses(w, session);
    client.Send(1202, w);
    VNKMessageWriter incoming;
    incoming.Byte(1);
    incoming.Word(client.ID);
    incoming.String(client.Name.CStr());
    Broadcast(session, 1003, incoming);
    VNKMessageWriter members;
    for (int i = 0; i < session.Members.Size(); ++i)
    {
        uint16_t user = session.Members[i];
        members.Word(user);
        members.String(m_Clients[user]->Name.CStr());
    }
    client.Send(1002, members);
    session.Members.PushBack(client.ID);
    for (VSSession2::ObjectTable::Iterator it = session.Objects.Begin(); it != session.Objects.End(); ++it)
        SendObject(client, it.GetKey(), *it);
    for (int i = 0; i < session.Messages.Size(); ++i)
    {
        VNKMessageWriter message;
        message.String(session.Messages[i].CStr());
        message.Byte(session.Flags[i]);
        message.Word(i + 1);
        client.Send(1403, message);
    }
}

void VSServer2::CreateSession(VSClient2 &client, VNKMessageReader &r)
{
    if (m_Sessions.Size() >= 65535)
        return client.Error(1301, 1103);
    VSSession2 session;
    session.Type = r.Read(16);
    session.Name = r.String();
    session.Limit = r.Word();
    client.Name = r.String();
    session.Master = client.ID;
    // The original client writes zero before a password as well as for a short session.
    session.LongSession = (r.Byte() & 2) != 0;
    if (!session.LongSession)
    {
        VNKMessageReader params = r;
        uint16_t length = params.Word();
        if (length > params.Remaining())
            session.Password = r.String();
    }
    session.Extra = r.Block();
    session.Members.PushBack(client.ID);
    while (r.Remaining())
    {
        VSClass2 item;
        item.Name = r.String();
        r.Byte();
        item.Sizes = r.Read(r.Byte());
        if (item.Sizes.Size() > 32 || session.Classes.Size() >= 1024)
            throw VNKInvalidMessage();
        session.Classes.PushBack(item);
    }
    uint16_t id = NextID(m_SessionSeed);
    while (!id || m_Sessions.IsHere(id))
        ++id;
    m_Sessions.Insert(id, new VSSession2(session));
    client.Room = id;
    client.Joining = 1103;
}

void VSServer2::SendList(VSClient2 &client, VNKMessageReader &r)
{
    VNKByteArray type = r.Read(16);
    uint8_t flags = r.Byte();
    VNKMessageWriter w;
    for (SessionTable::Iterator it = m_Sessions.Begin(); it != m_Sessions.End(); ++it)
    {
        VSSession2 &session = **it;
        if (m_Clients[session.Master]->Joining)
            continue;
        int status = (session.Members.Size() >= session.Limit ? 1 : 0) | (session.Password.Length() ? 2 : 0) |
                     (session.Locked ? 4 : 0);
        if (!VNKEqualBuffers(session.Type, type) || (status & ~flags))
            continue;
        w.Word(it.GetKey());
        w.String(session.Name.CStr());
        w.String(m_Clients[session.Master]->Name.CStr());
        w.Word(session.Members.Size());
        w.Word(session.Limit);
        w.Byte(status);
        w.Byte(session.Extra.Size() != 0);
        if (session.Extra.Size())
        {
            w.Dword(session.Extra.Size());
            w.Append(session.Extra);
        }
    }
    client.Send(1102, w);
}

void VSServer2::RelayMessage(VSClient2 &client, VSSession2 &session, uint16_t code, VNKMessageReader &r)
{
    bool named = code == 1401 || code == 1405;
    bool group = code == 1405 || code == 1406;
    while (r.Remaining())
    {
        int index;
        if (named)
        {
            XString name = r.String();
            uint8_t flags = r.Byte();
            index = 0;
            while (index < session.Messages.Size() && session.Messages[index] != name)
                ++index;
            if (index == session.Messages.Size())
            {
                if (index >= 4096)
                    throw VNKInvalidMessage();
                session.Messages.PushBack(name);
                session.Flags.PushBack(flags);
                VNKMessageWriter definition;
                definition.String(name.CStr());
                definition.Byte(flags);
                definition.Word(index + 1);
                Broadcast(session, 1403, definition);
            }
        }
        else
            index = (int)r.Word() - 1;
        if (index < 0 || index >= session.Messages.Size())
            throw VNKInvalidMessage();
        XArray<uint16_t> targets;
        int count = group ? r.Word() : 1;
        for (int i = 0; i < count; ++i)
        {
            uint16_t id = r.Word();
            if (!group && !id)
                targets = session.Members;
            else if (session.Members.Find(id) != session.Members.End() && targets.Find(id) == targets.End())
                targets.PushBack(id);
        }
        VNKMessageWriter w;
        w.Word(client.ID);
        w.Byte(targets.Size() == 1);
        w.Word(index + 1);
        w.Append(r.Block());
        for (int i = 0; i < targets.Size(); ++i)
            if (!(session.Flags[index] & 2) || targets[i] != session.Master)
                m_Clients[targets[i]]->Send(1404, w);
    }
}

void VSServer2::ReceiveSession(VSClient2 &client, uint16_t code, VNKMessageReader &r)
{
    if (code == 1101)
        return SendList(client, r);
    if (code == 1103 || code == 1104)
    {
        if (client.Room)
            return client.Error(1305, code);
        if (code == 1103)
            return CreateSession(client, r);
        return JoinSession(client, r);
    }
    if (!client.Room)
        return;
    VSSession2 &session = *m_Sessions[client.Room];
    VNKMessageWriter w;
    if (client.Joining && code != 1501 && code != 1503)
        return;
    switch (code)
    {
    case 1503:
        EnterSession(client, session);
        break;
    case 1105:
    case 1106:
        LeaveSession(client, false);
        break;
    case 1107:
    case 1108:
        if (session.Master != client.ID)
            return client.Error(1305, code);
        session.Locked = code == 1107;
        client.Send(code == 1107 ? 1205 : 1206);
        break;
    case 1109:
    {
        uint16_t id = r.Word();
        if (session.Master == client.ID && id != client.ID && session.Members.Find(id) != session.Members.End())
            LeaveSession(*m_Clients[id], true);
        break;
    }
    case 1110:
        client.Name = r.String();
        w.Word(client.ID);
        w.String(client.Name.CStr());
        Broadcast(session, 1207, w);
        break;
    case 1401:
    case 1402:
    case 1405:
    case 1406:
        RelayMessage(client, session, code, r);
        break;
    case 1501:
    {
        float ms = session.Timer.Current();
        if (session.LongSession)
        {
            int periods = (int)(ms / 14400000.0f);
            w.Dword(periods);
            ms -= periods * 14400000.0f;
        }
        w.Float(ms);
        client.Send(1502, w);
        break;
    }
    case 1603:
    case 1606:
    case 1607:
    case 1608:
    case 1609:
        ReceiveObject(client, session, code, r);
        break;
    }
}
