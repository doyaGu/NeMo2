package org.nemo2.android;

import java.io.*;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.zip.ZipEntry;
import java.util.zip.ZipOutputStream;

public final class ProjectStoreTest {
    private static final byte[] PAYLOAD = {1, 2, 3, 4};
    private static byte[] archive(String... paths) throws IOException {
        ByteArrayOutputStream buffer = new ByteArrayOutputStream();
        try (ZipOutputStream zip = new ZipOutputStream(buffer)) {
            for (String name : paths) {
                zip.putNextEntry(new ZipEntry(name));
                zip.write(PAYLOAD);
                zip.closeEntry();
            }
        }
        return buffer.toByteArray();
    }

    private static void reject(ProjectStore store, ProjectStore.Source source, File expected) throws IOException {
        try {
            store.install(source, root -> ProjectStore.child(root, "entry.cmo"));
            throw new AssertionError("Invalid import accepted");
        } catch (IOException failure) {
            if (!expected.equals(store.current())) throw new AssertionError("Active version replaced");
        }
    }

    public static void main(String[] args) throws Exception {
        File root = new File(args[0]).getCanonicalFile();
        ProjectStore store = new ProjectStore(root, 12);
        File first = store.install(w -> {
            w.directory("Modèle");
            w.directory("Modèle/Textures");
            w.directory("Common");
            w.file("Modèle/scene.nmo", new ByteArrayInputStream(PAYLOAD));
        }, content -> ProjectStore.child(ProjectStore.child(content, "Modèle"), "SCENE.NMO"));
        File model = new File(first, "Modèle");
        File shared = new File(first, "Common");
        if (!java.util.Arrays.equals(ProjectStore.resourceFolders(first, first), new File[]{shared, model}) ||
                !java.util.Arrays.equals(ProjectStore.resourceFolders(first, model),
                        new File[]{new File(model, "Textures"), shared}))
            throw new AssertionError("Local resources must precede shared project folders");
        for (String invalid : new String[]{"../escape", "/absolute", "a/../../x", "D:/outside", "entry.CMO",
                                          "a//b", "a/./b", "..\\outside"}) {
            reject(store, ProjectStore.zip(new ByteArrayInputStream(archive("entry.cmo", invalid))), first);
        }
        reject(store, ProjectStore.zip(new ByteArrayInputStream(new byte[]{0, 1})), first);
        reject(store, ProjectStore.zip(new ByteArrayInputStream(archive("entry.cmo", "a", "b", "c"))), first);
        reject(store, w -> { w.file("entry.cmo", new ByteArrayInputStream(PAYLOAD)); throw new IOException("disk full"); }, first);
        reject(store, w -> { throw new InterruptedIOException(); }, first);
        ArrayList<File> entries = new ArrayList<>();
        File next = store.install(ProjectStore.zip(new ByteArrayInputStream(archive("entry.cmo", "data/café.nmo"))),
                content -> ProjectStore.collect(content, entries, ".cmo", ".nmo"));
        if (!next.equals(store.current()) || first.exists()) throw new AssertionError("Uncommitted version");
        if (entries.size() != 2 || !entries.contains(new File(next, "entry.cmo")) ||
                !entries.contains(new File(next, "data/café.nmo")) || !entries.stream().allMatch(File::isFile))
            throw new AssertionError("Validated entries must remain usable after publication");
        ProjectStore.Source directory = w -> w.file("main.cmo", new ByteArrayInputStream(PAYLOAD));
        File a = store.install("content://provider/tree/A", directory, content -> {});
        File saveA = ProjectStore.saves(root, a, new File(a, "main.cmo"));
        File b = store.install("content://provider/document/B.zip",
                ProjectStore.zip(new ByteArrayInputStream(archive("main.cmo"))), content -> {});
        if (saveA.equals(ProjectStore.saves(root, b, new File(b, "main.cmo"))))
            throw new AssertionError("Unrelated projects shared saves");
        File again = store.install("content://provider/tree/A", directory, content -> {});
        File current = new File(again, "main.cmo");
        if (!current.equals(ProjectStore.transition(again, current, "")) ||
            !current.equals(ProjectStore.transition(again, new File(again, "start.cmo"), current.getPath())))
            throw new AssertionError("Restart or LoadCMO chose the wrong entry");
        for (File invalid : new File[]{new File(root, "current"), new File(again, "missing.cmo"), again}) {
            try {
                ProjectStore.transition(again, current, invalid.getPath());
                throw new AssertionError("Accepted invalid LoadCMO target");
            } catch (IOException expected) {}
        }
        if (!saveA.equals(ProjectStore.saves(root, store.current(), new File(again, "main.cmo"))) ||
                saveA.equals(ProjectStore.saves(root, again, new File(again, "other/main.cmo"))))
            throw new AssertionError("Save identity must follow the source and entry");
        System.out.println("ProjectStore: imports, Unicode, limits, rollback, save isolation and transitions passed");
        File state = new File(root, "saves/orbit");
        CheckpointFile checkpoint = new CheckpointFile(state);
        if (checkpoint.read() != null) throw new AssertionError("Unexpected initial snapshot");
        byte[] payload = {1, 0, 0, 0, 2, 3, 4, 5};
        checkpoint.write(payload);
        Files.write(new File(state.getParentFile(), "orbit.tmp").toPath(), PAYLOAD);
        if (!java.util.Arrays.equals(new CheckpointFile(state).read(), payload))
            throw new AssertionError("Interrupted write lost valid snapshot");
        byte[] corrupt = Files.readAllBytes(state.toPath());
        corrupt[corrupt.length - 1] ^= 1;
        Files.write(state.toPath(), corrupt);
        try {
            checkpoint.read();
            throw new AssertionError("Invalid CRC accepted");
        } catch (IOException expected) {}
        System.out.println("CheckpointFile: restart, interrupted write and checksum passed");
    }
}
