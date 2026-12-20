package org.nemo2.android;

import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.Locale;
import java.util.UUID;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;

/** Private, versioned imports. A project becomes visible by replacing one small pointer. */
public final class ProjectStore {
    private final File storage;
    private final long limit;

    public ProjectStore(File storage) {
        this(storage, 2L << 30);
    }

    ProjectStore(File storage, long limit) {
        this.storage = storage;
        this.limit = limit;
    }

    public interface Source { void copy(Writer writer) throws IOException; }
    public interface Validator { void validate(File root) throws IOException; }

    public static final class Writer {
        private final File root;
        private final HashSet<String> names = new HashSet<>();
        private final byte[] buffer = new byte[65536];
        private long remaining;

        private Writer(File root, long limit) {
            this.root = root;
            remaining = limit;
        }

        private File destination(String name) throws IOException {
            if (Thread.currentThread().isInterrupted()) throw new InterruptedIOException();
            if (name.length() > 1024 || name.indexOf(':') >= 0 || name.indexOf('\\') >= 0 ||
                    name.indexOf('\0') >= 0 || names.size() >= 32768 ||
                    !names.add(name.toLowerCase(Locale.ROOT))) throw new IOException("Duplicate path or path limit exceeded · " + name);
            String[] parts = name.split("/", -1);
            if (parts.length > 32) throw new IOException("Folder nesting limit exceeded");
            for (String part : parts)
                if (part.isEmpty() || part.equals(".") || part.equals("..")) throw new IOException("Invalid path · " + name);
            File output = new File(root, name);
            if (!output.getCanonicalPath().startsWith(root.getPath() + File.separator))
                throw new IOException("Path is outside the project folder");
            return output;
        }

        public void directory(String name) throws IOException {
            Files.createDirectories(destination(name).toPath());
        }

        public void file(String name, InputStream source) throws IOException {
            File target = destination(name);
            Files.createDirectories(target.getParentFile().toPath());
            if (!target.createNewFile()) throw new IOException("Duplicate file · " + name);
            try (FileOutputStream out = new FileOutputStream(target)) {
                for (int n; (n = source.read(buffer)) != -1;) {
                    if (Thread.currentThread().isInterrupted()) throw new InterruptedIOException();
                    if ((remaining -= n) < 0) throw new IOException("Project size limit exceeded");
                    out.write(buffer, 0, n);
                }
            }
        }
    }

    public static Source zip(InputStream stream) {
        return writer -> {
            try (ZipInputStream zip = new ZipInputStream(new BufferedInputStream(stream))) {
                for (ZipEntry entry; (entry = zip.getNextEntry()) != null;) {
                    String name = entry.getName().replace('\\', '/');
                    if (entry.isDirectory()) {
                        writer.directory(name.substring(0, name.length() - 1));
                        if (zip.read() != -1) throw new IOException("A directory entry contains file data");
                    } else writer.file(name, zip);
                    zip.closeEntry();
                }
            }
        };
    }

    public File current() throws IOException {
        File marker = new File(storage, "current");
        if (!marker.isFile()) return null;
        String id = new String(Files.readAllBytes(marker.toPath()), StandardCharsets.UTF_8);
        if (!id.matches("project-([0-9a-f]{32}-)?[0-9]+")) throw new IOException("Invalid project version");
        File active = new File(storage, id);
        if (!active.isDirectory()) throw new IOException("Project files are missing");
        return active;
    }

    private static void discard(File file) {
        File[] files = file.listFiles();
        if (files != null) for (File child : files) discard(child);
        if (!file.delete() && file.exists()) file.deleteOnExit();
    }

    static File transition(File content, File current, String resolved) throws IOException {
        File target = resolved.isEmpty() ? current : new File(resolved);
        target = target.getCanonicalFile();
        if (!target.isFile() || !target.toPath().startsWith(content.getCanonicalFile().toPath()))
            throw new IOException("Invalid project entry · " + target.getName());
        return target;
    }

    static File saves(File files, File root, File entry) {
        String version = root.getName();
        String relative = root.toPath().relativize(entry.toPath()).toString();
        // Imports predating source IDs retain their original save location.
        int end = version.lastIndexOf('-');
        String key = end > "project-".length() ? version.substring(0, end) + "/" : "";
        return new File(files, "saves/" + key + relative);
    }

    public File install(Source source, Validator validator) throws IOException {
        return install(null, source, validator);
    }

    synchronized File install(String uri, Source source, Validator validator) throws IOException {
        Files.createDirectories(storage.toPath());
        File previous = current();
        String prefix = "project-";
        if (uri != null)
            prefix += UUID.nameUUIDFromBytes(uri.getBytes(StandardCharsets.UTF_8)).toString().replace("-", "") + "-";
        File incoming = Files.createTempDirectory(storage.toPath(), prefix).toFile().getCanonicalFile();
        boolean committed = false;
        try {
            source.copy(new Writer(incoming, limit));
            validator.validate(incoming);
            if (Thread.currentThread().isInterrupted()) throw new InterruptedIOException();
            File pending = new File(storage, "current.pending");
            try (FileOutputStream file = new FileOutputStream(pending)) {
                file.write(incoming.getName().getBytes(StandardCharsets.UTF_8));
                file.getFD().sync();
            }
            Files.move(pending.toPath(), new File(storage, "current").toPath(),
                    StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
            committed = true;
            if (previous != null) discard(previous);
            return incoming;
        } finally {
            if (!committed) discard(incoming);
        }
    }

    static File[] resourceFolders(File root, File directory) throws IOException {
        File[] local = directory.listFiles(File::isDirectory);
        if (local == null) throw new IOException("Cannot read the resource folder");
        Arrays.sort(local);
        if (root.equals(directory)) return local;

        // Nested entries may share assets at the project root. Keep local folders first.
        File[] shared = root.listFiles(f -> f.isDirectory() && !f.equals(directory));
        if (shared == null) throw new IOException("Cannot read the project folder");
        Arrays.sort(shared);
        File[] folders = Arrays.copyOf(local, local.length + shared.length);
        System.arraycopy(shared, 0, folders, local.length, shared.length);
        return folders;
    }

    public static File child(File directory, String name) throws IOException {
        File[] files = directory.listFiles();
        if (files != null) for (File f : files) if (name.equalsIgnoreCase(f.getName())) return f;
        throw new IOException("Missing file · " + name);
    }

    public static void collect(File root, ArrayList<File> entries, String... extensions) throws IOException {
        File[] files = root.listFiles();
        if (files == null) throw new IOException("Cannot read · " + root.getName());
        for (File f : files) {
            if (f.isDirectory()) collect(f, entries, extensions);
            else for (String suffix : extensions)
                if (f.getName().toLowerCase(Locale.ROOT).endsWith(suffix)) entries.add(f);
        }
    }
}
