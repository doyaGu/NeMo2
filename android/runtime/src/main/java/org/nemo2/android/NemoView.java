package org.nemo2.android;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.pm.PackageManager;
import android.text.InputFilter;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.SystemClock;
import android.util.DisplayMetrics;
import android.util.Log;
import android.view.Choreographer;
import android.view.MotionEvent;
import android.view.KeyEvent;
import android.view.ScaleGestureDetector;
import android.view.Surface;
import android.view.SurfaceHolder;
import android.view.SurfaceView;
import android.view.WindowManager;
import android.view.inputmethod.EditorInfo;
import android.widget.EditText;

import org.libsdl.app.SDL;
import org.libsdl.app.SDLActivity;

import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Consumer;
import java.util.function.IntUnaryOperator;
import java.util.function.Supplier;

/** Construct and control on the UI thread. Close from Activity.onDestroy. */
public final class NemoView extends SurfaceView implements SurfaceHolder.Callback, AutoCloseable {
    private static final Handler worker;
    private static final ExecutorService storage = Executors.newSingleThreadExecutor();
    private static final ArrayList<NemoView> owners = new ArrayList<>();
    static {
        System.loadLibrary("SDL3");
        System.loadLibrary("nemo_android");
        HandlerThread thread = new HandlerThread("NeMo2");
        thread.start();
        worker = new Handler(thread.getLooper());
        worker.post(() -> {
            SDL.setupJNI();
            SDL.initialize();
            SDLActivity.nativeInitMainThread();
        });
    }

    private final Activity activity;
    private AlertDialog editor;
    private final String module, filename;
    private final String[] paths;
    private final Consumer<String> error;
    private volatile Runnable onBreakpoint;
    public enum Content { SCENE, MODEL, NO_MESH }
    private Content content;
    private Consumer<Content> onContent;
    private Consumer<File> onProject;
    private boolean preview;
    private final ScaleGestureDetector zoom;
    private static boolean fontsReady;
    private static PlaybackFocus focus;
    private final Consumer<Boolean> output = audible -> nativeSetAudible(this.handle, audible);
    private boolean playingAudio;
    private long lastAudio;
    private volatile int generation;
    private final Object surfaceUse = new Object();
    private volatile boolean closed, foreground, paused;
    // Only the engine thread accesses the native handle and frame scheduler.
    private long handle, frames;
    private int attached = -1;
    private boolean scheduled;
    private int[] keyScans;
    private IntUnaryOperator keySource;
    private int keyMask;
    private final long[] pressedAt = new long[512];
    private final boolean[] pendingUp = new boolean[512];
    private String typing = "";
    private int typingKey;
    private CheckpointFile checkpoint;
    private long nextCapture;
    private boolean restored;
    private final AtomicReference<byte[]> pending = new AtomicReference<>();
    private final Choreographer.FrameCallback callback = this::frame;
    private final Choreographer.FrameCallback repaint = ignored -> redraw();

    /**
     * Single-owner handoff across a configuration change. No View, Surface,
     * Activity, listener or worker callback is retained. Never save in a Bundle.
     */
    public static final class Retained implements AutoCloseable {
        private final String module, filename;
        private final String[] paths;
        private final CheckpointFile checkpoint;
        private final boolean paused;
        private long handle, frames, nextCapture;
        private boolean restored;
        private boolean consumed;

        private Retained(NemoView view) {
            module = view.module;
            filename = view.filename;
            paths = view.paths;
            checkpoint = view.checkpoint;
            paused = view.paused;
            // Detach, transfer and reattach run in order on the same engine thread.
            worker.post(() -> {
                frames = view.frames;
                nextCapture = view.nextCapture;
                restored = view.restored;
                handle = view.handle;
                view.handle = 0;
            });
        }

        /** Consume on the UI thread of the replacement Activity. */
        public NemoView attach(Activity activity, Consumer<String> error) {
            if (consumed) throw new IllegalStateException("Session already transferred");
            NemoView view = new NemoView(activity, module, filename, paths, error);
            view.checkpoint = checkpoint;
            view.paused = paused;
            worker.post(() -> {
                view.frames = frames;
                view.nextCapture = nextCapture;
                view.restored = restored;
                view.handle = handle;
                if (handle != 0) Log.d("NeMo2", "Retained session at frame " + frames + " paused=" + paused);
                handle = 0;
            });
            consumed = true;
            return view;
        }

        @Override public void close() {
            if (consumed) return;
            consumed = true;
            worker.post(() -> {
                if (handle != 0) nativeClose(handle);
                handle = 0;
            });
        }
    }

    public static NemoView scene(Activity activity, String library, Consumer<String> error) {
        return scene(activity, library, null, error);
    }

    /** Supply a different stable key for every independent scene in the app. */
    public static NemoView scene(Activity activity, String library, String slot, Consumer<String> error) {
        if (!library.matches("[A-Za-z0-9_]+")) throw new IllegalArgumentException("Expected an APK library name");
        if (slot != null && !slot.matches("[A-Za-z0-9_-]{1,64}")) throw new IllegalArgumentException("Invalid checkpoint key");
        NemoView view = new NemoView(activity, System.mapLibraryName(library), "", new String[0], error);
        if (slot != null) {
            view.checkpoint = new CheckpointFile(new File(activity.getFilesDir(), "checkpoints/" + library + "/" + slot));
        }
        return view;
    }

    public static NemoView composition(Activity activity, File file, File content, File saves,
                                       File[] roots, Consumer<String> error) {
        return composition(activity, file, content, saves, roots, "", error);
    }

    public static NemoView composition(Activity activity, File file, File content, File saves,
                                       File[] roots, String library, Consumer<String> error) {
        if (!library.matches("[A-Za-z0-9_]*")) throw new IllegalArgumentException("Expected an APK library name");
        String[] paths = new String[roots.length + 3];
        paths[0] = saves.getAbsolutePath();
        paths[1] = content.getAbsolutePath();
        paths[2] = file.getAbsoluteFile().getParent();
        for (int i = 0; i < roots.length; ++i) paths[i + 3] = roots[i].getAbsolutePath();
        return new NemoView(activity, library.isEmpty() ? "" : System.mapLibraryName(library),
                file.getAbsolutePath(), paths, error);
    }

    private NemoView(Activity activity, String module, String filename, String[] paths, Consumer<String> error) {
        super(activity);
        this.activity = activity;
        this.module = module;
        this.filename = filename;
        this.paths = paths;
        this.error = error;
        zoom = new ScaleGestureDetector(activity, new ScaleGestureDetector.SimpleOnScaleGestureListener() {
            @Override public boolean onScale(ScaleGestureDetector detector) {
                int token = generation;
                float scale = detector.getScaleFactor();
                worker.post(() -> {
                    if (token == attached && ready() && preview) {
                        nativeZoom(handle, scale);
                        schedule();
                    }
                });
                return true;
            }
        });
        getHolder().addCallback(this);
        setFocusableInTouchMode(true);
        worker.post(() -> owners.add(this));
    }

    private boolean hasSurface() {
        return handle != 0 && attached == generation;
    }

    private boolean ready() {
        return !closed && foreground && !paused && hasSurface();
    }

    private void schedule() {
        if (ready() && !scheduled) {
            scheduled = true;
            Choreographer.getInstance().postFrameCallback(callback);
        }
    }

    private void cancelFrame() {
        if (!scheduled) return;
        Choreographer.getInstance().removeFrameCallback(callback);
        scheduled = false;
    }

    private void frame(long ignored) {
        scheduled = false;
        if (!ready()) return;
        if (typingKey != 0) {
            nativeKey(handle, typingKey, false);
            typingKey = 0;
        } else if (!typing.isEmpty()) {
            char ch = typing.charAt(0);
            typing = typing.substring(1);
            typingKey = ch == ' ' ? 44 : ch == '0' ? 39 : ch <= '9' ? 30 + ch - '1' : 4 + ch - 'A';
            nativeKey(handle, typingKey, true);
        }
        if (keySource != null) {
            // An input source can enter native scene code before nativeFrame.
            nativeSelectSession(handle);
            applyKeys(keySource.applyAsInt(keyMask));
        }
        // Request the next vsync before rendering can run past it. Static
        // previews still draw only after an interaction or resize.
        if (!preview) schedule();
        if (!processFrame()) {
            cancelFrame();
            return;
        }
        if (!preview && ready() && nativeWantsAudio(handle)) {
            lastAudio = SystemClock.elapsedRealtime();
            if (!playingAudio) {
                if (focus == null) focus = new PlaybackFocus(new SystemAudioFocus(activity, worker));
                focus.start(output);
                playingAudio = true;
            }
        } else if (playingAudio && SystemClock.elapsedRealtime() - lastAudio >= 1000) {
            // Do not repeatedly interrupt other apps between short sound effects.
            stopAudio();
        }
        if (++frames % 300 == 1) Log.d("NeMo2", "session=" + hashCode() + " surface=" + attached + " frame=" + frames);
        if (checkpoint != null && SystemClock.elapsedRealtime() >= nextCapture) capture();
        for (int i = 0; i < pendingUp.length; ++i) {
            if (pendingUp[i]) {
                nativeKey(handle, i, false);
                pendingUp[i] = false;
            }
        }
    }

    private boolean processFrame() {
        int result;
        synchronized (surfaceUse) {
            if (closed || !hasSurface()) return false;
            result = nativeFrame(handle);
        }
        if (result == 0) return true;
        if (result == 4) {
            if (paused || preview) retryRedraw();
            return true;
        }
        if (result == 2) {
            pauseAtBreakpoint();
        } else if (result == 1) {
            release();
            activity.runOnUiThread(() -> { if (!closed) error.accept("Project closed"); });
        } else if (result == 3 && paths.length >= 2) {
            stopAudio();
            nativePause(handle);
            try {
                File target = ProjectStore.transition(new File(paths[1]), new File(filename), nativeNextProject(handle));
                activity.runOnUiThread(() -> {
                    if (closed) return;
                    if (onProject != null) onProject.accept(target);
                    else error.accept("No project switch handler is registered.");
                });
            } catch (IOException e) { fail(e.getMessage()); }
        } else fail("NeMo2 frame error " + result);
        return false;
    }

    private void retryRedraw() {
        Choreographer clock = Choreographer.getInstance();
        clock.removeFrameCallback(repaint);
        clock.postFrameCallback(repaint);
    }

    private void redraw() {
        int result;
        synchronized (surfaceUse) {
            if (closed || !hasSurface() || (!paused && !preview)) return;
            result = nativeRedraw(handle);
        }
        if (result == 4) retryRedraw();
        else if (result != 0) fail("Cannot repaint scene");
    }

    private void capture() {
        if (checkpoint == null || handle == 0 || frames == 0) return;
        nextCapture = SystemClock.elapsedRealtime() + 30000;
        byte[] state = nativeCapture(handle);
        if (state == null || pending.getAndSet(state) != null) return;
        storage.execute(() -> {
            byte[] latest = pending.getAndSet(null);
            try { checkpoint.write(latest); }
            catch (IOException e) { Log.e("NeMo2", "Checkpoint not written", e); }
        });
    }

    public void requestCheckpoint() { worker.post(this::capture); }

    private void restore() {
        if (restored || checkpoint == null) return;
        restored = true;
        nextCapture = SystemClock.elapsedRealtime() + 30000;
        try {
            byte[] state = storage.submit(checkpoint::read).get();
            if (state == null) return;
            if (nativeRestore(handle, state)) Log.i("NeMo2", "Restored scene " + hashCode());
            else Log.w("NeMo2", "Incompatible scene checkpoint");
        } catch (java.util.concurrent.ExecutionException e) {
            Log.w("NeMo2", "Scene checkpoint unavailable", e.getCause());
        } catch (InterruptedException e) { Thread.currentThread().interrupt(); }
    }

    private void fail(String reason) {
        Log.e("NeMo2", reason);
        release();
        activity.runOnUiThread(() -> { if (!closed) error.accept(reason); });
    }

    private void stopAudio() {
        if (playingAudio) focus.stop(output);
        playingAudio = false;
    }

    private void release() {
        stopAudio();
        attached = -1;
        if (handle != 0) nativeClose(handle);
        handle = 0;
    }

    @Override public void surfaceCreated(SurfaceHolder holder) {}

    private void prepareStorage() throws IOException {
        if (paths.length > 0) Files.createDirectories(new File(paths[0]).toPath());
        if (fontsReady) return;
        File dir = new File(activity.getFilesDir(), "Fonts");
        Files.createDirectories(dir.toPath());
        for (String name : activity.getAssets().list("Fonts")) {
            File tmp = new File(dir, name + ".tmp");
            try (InputStream input = activity.getAssets().open("Fonts/" + name)) {
                Files.copy(input, tmp.toPath(), StandardCopyOption.REPLACE_EXISTING);
            }
            Files.move(tmp.toPath(), new File(dir, name).toPath(), StandardCopyOption.ATOMIC_MOVE);
        }
        fontsReady = true;
    }

    @Override public void surfaceChanged(SurfaceHolder holder, int format, int width, int height) {
        if (closed || width <= 0 || height <= 0) return;
        final int token = ++generation;
        final Surface surface = holder.getSurface();
        DisplayMetrics metrics = getResources().getDisplayMetrics();
        float rate = getDisplay() != null ? getDisplay().getRefreshRate() : 60f;
        worker.post(() -> {
            if (closed || generation != token) return;
            stopAudio();
            clearInput();
            if (!activity.getPackageManager().hasSystemFeature(PackageManager.FEATURE_VULKAN_HARDWARE_VERSION,
                    0x00401000)) {
                fail("NeMo2 requires Vulkan 1.1 or later. This device does not report support.");
                return;
            }
            try { prepareStorage(); }
            catch (IOException e) { fail(e.toString()); return; }
            SDL.setContext(activity);
            SDLActivity.nativeSetNaturalOrientation(SDLActivity.getNaturalOrientation());
            SDLActivity.onNativeRotationChanged(SDLActivity.getCurrentRotation());
            SDLActivity.nativeSetScreenResolution(width, height, metrics.widthPixels, metrics.heightPixels,
                    metrics.density, rate);
            bindSurface(token, surface, format, width, height, true);
        });
    }

    private void bindSurface(int token, Surface surface, int format, int width, int height, boolean retry) {
        final boolean initial = handle == 0;
        String issue;
        synchronized (surfaceUse) {
            if (closed || generation != token) return;
            if (initial) handle = nativeOpen();
            if (handle == 0) {
                fail("NeMo2 startup failed · " + nativeError());
                return;
            }
            issue = surface.isValid() ? nativeSetWindow(handle, surface, format, width, height)
                                      : "Surface unavailable";
            // Scene callbacks may change application state. Never replay them on a window retry.
            if (issue == null) {
                retry = false;
                issue = nativeAttach(handle, width, height, module, filename, paths);
            }
            if (issue != null) nativeDetach(handle);
        }
        if (issue != null) {
            attached = -1;
            if (initial) fail(issue);
            else if (retry) {
                Log.w("NeMo2", issue);
                Choreographer.getInstance().postFrameCallback(new Choreographer.FrameCallback() {
                    @Override public void doFrame(long time) {
                        bindSurface(token, surface, format, width, height, false);
                    }
                });
            } else {
                final String reason = issue;
                Log.e("NeMo2", reason);
                activity.runOnUiThread(new Runnable() {
                    @Override public void run() {
                        if (!closed && generation == token) error.accept(reason);
                    }
                });
            }
            return;
        }
        attached = token;
        Content kind = Content.values()[nativeContent(handle)];
        preview = kind != Content.SCENE;
        activity.runOnUiThread(() -> {
            if (closed || token != generation || content == kind) return;
            content = kind;
            if (onContent != null) onContent.accept(kind);
        });
        restore();
        if (paused) redraw();
        schedule();
    }

    private void unbind(boolean finish, boolean retain) {
        if (finish) {
            closed = true;
            getHolder().removeCallback(this);
            if (editor != null) editor.dismiss();
        }
        // Wait only for this Surface's current use. No queued frame can pass
        // the generation check once Android takes the Surface back.
        synchronized (surfaceUse) { ++generation; }
        worker.post(() -> {
            cancelFrame();
            Choreographer.getInstance().removeFrameCallback(repaint);
            stopAudio();
            clearInput();
            capture();
            attached = -1;
            if (finish && !retain) release();
            else if (handle != 0) nativeDetach(handle);
            if (finish) {
                owners.remove(this);
                SDL.setContext(owners.isEmpty() ? null : owners.get(owners.size() - 1).activity);
            }
        });
    }

    @Override public void surfaceDestroyed(SurfaceHolder holder) {
        if (!closed) unbind(false, false);
    }

    /** Release the old window and transfer the whole paused native world. */
    public Retained retain() {
        if (closed) throw new IllegalStateException("View already closed");
        unbind(true, true);
        return new Retained(this);
    }

    public boolean isPaused() { return paused; }

    @Override public void close() {
        if (!closed) unbind(true, false);
    }

    public void setForeground(boolean value) {
        foreground = value;
        updateState(value);
    }

    public void setPaused(boolean value) {
        paused = value;
        updateState(!value);
    }

    private void updateState(boolean resume) {
        worker.post(() -> {
            if (!resume && handle != 0) {
                stopAudio();
                capture();
                clearInput();
                nativePause(handle);
            }
            schedule();
        });
    }

    /** Poll continuous controls on the engine thread before each input frame.
     * The source receives the previous mask and returns one bit per SDL scancode.
     * Pass null as the source to release the keys and stop polling. */
    public void setKeySource(int[] scancodes, IntUnaryOperator source) {
        int[] scans = source == null ? null : scancodes.clone();
        if (scans != null) {
            if (scans.length > Integer.SIZE) throw new IllegalArgumentException("Too many keys");
            for (int code : scans)
                if (code <= 0 || code >= pendingUp.length) throw new IllegalArgumentException("Invalid scancode");
        }
        worker.post(() -> {
            if (keyMask != 0 && ready()) applyKeys(0);
            keyMask = 0;
            keyScans = scans;
            keySource = source;
        });
    }

    private void applyKeys(int mask) {
        int changed = mask ^ keyMask;
        if (changed == 0) return;
        for (int i = 0; i < keyScans.length; ++i) {
            int bit = 1 << i;
            if ((changed & bit) != 0) nativeKey(handle, keyScans[i], (mask & bit) != 0);
        }
        keyMask = mask;
    }

    public void sendKey(int scancode, boolean down) {
        int token = generation;
        if (scancode <= 0 || scancode >= pendingUp.length) return;
        worker.post(() -> {
            if (token != attached || !ready()) return;
            // Keep quick taps visible to at least one CK input poll.
            if (!down && pressedAt[scancode] == frames + 1) pendingUp[scancode] = true;
            else {
                pressedAt[scancode] = down ? frames + 1 : 0;
                pendingUp[scancode] = false;
                nativeKey(handle, scancode, down);
            }
        });
    }

    private void clearInput() {
        keyMask = 0;
        typing = "";
        typingKey = 0;
        java.util.Arrays.fill(pressedAt, 0);
        java.util.Arrays.fill(pendingUp, false);
    }

    /** Submit the final value of an Android editor to this context as OnTextInput. */
    public void commitText(String text) {
        if (text.length() > 4096 || text.indexOf(0) >= 0) throw new IllegalArgumentException("Invalid text");
        int token = generation;
        worker.post(() -> { if (token == attached && ready()) nativeCommitText(handle, text); });
    }

    /** The system editor owns composition, selection, deletion and clipboard handling. */
    public void promptText(String title, String initial, int limit, Consumer<String> submit) {
        if (closed || editor != null) return;
        if (limit < 1 || limit > 4096) throw new IllegalArgumentException("Invalid editor limit");
        EditText field = new EditText(activity);
        field.setSingleLine();
        field.setImeOptions(EditorInfo.IME_ACTION_DONE);
        field.setFilters(new InputFilter[]{new InputFilter.LengthFilter(limit)});
        field.setText(initial);
        field.selectAll();
        AlertDialog dialog = new AlertDialog.Builder(activity).setTitle(title).setView(field)
                .setNegativeButton(android.R.string.cancel, null)
                .setPositiveButton(android.R.string.ok, (d, which) -> {
                    if (!closed) submit.accept(field.getText().toString().replace("\u0000", ""));
                }).create();
        editor = dialog;
        dialog.setOnDismissListener(d -> editor = null);
        field.setOnEditorActionListener((v, action, event) -> {
            if (action != EditorInfo.IME_ACTION_DONE) return false;
            dialog.getButton(AlertDialog.BUTTON_POSITIVE).performClick();
            return true;
        });
        field.requestFocus();
        dialog.getWindow().setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_STATE_ALWAYS_VISIBLE);
        dialog.show();
    }

    @Override public void onWindowFocusChanged(boolean hasFocus) {
        super.onWindowFocusChanged(hasFocus);
        if (hasFocus || closed) return;
        int token = generation;
        worker.post(() -> {
            if (attached != token || handle == 0) return;
            clearInput();
            nativeTouch(handle, MotionEvent.ACTION_CANCEL, -1, 0, 0);
        });
    }

    /** Compatibility input for compositions that consume legacy keyboard scancodes. */
    public void typeLegacyText(String text) {
        int token = generation;
        String value = text.toUpperCase(java.util.Locale.ROOT).replaceAll("[^A-Z0-9 ]", "");
        worker.post(() -> { if (token == attached && ready()) typing = value; });
    }

    private static int scan(int key) {
        if (key >= KeyEvent.KEYCODE_F1 && key <= KeyEvent.KEYCODE_F12) return 58 + key - KeyEvent.KEYCODE_F1;
        if (key >= KeyEvent.KEYCODE_A && key <= KeyEvent.KEYCODE_Z) return 4 + key - KeyEvent.KEYCODE_A;
        if (key >= KeyEvent.KEYCODE_1 && key <= KeyEvent.KEYCODE_9) return 30 + key - KeyEvent.KEYCODE_1;
        switch (key) {
            case KeyEvent.KEYCODE_0: return 39;
            case KeyEvent.KEYCODE_DPAD_CENTER:
            case KeyEvent.KEYCODE_ENTER: return 40;
            case KeyEvent.KEYCODE_ESCAPE: return 41;
            case KeyEvent.KEYCODE_DEL: return 42;
            case KeyEvent.KEYCODE_TAB: return 43;
            case KeyEvent.KEYCODE_SPACE: return 44;
            case KeyEvent.KEYCODE_MINUS: return 45;
            case KeyEvent.KEYCODE_EQUALS: return 46;
            case KeyEvent.KEYCODE_LEFT_BRACKET: return 47;
            case KeyEvent.KEYCODE_RIGHT_BRACKET: return 48;
            case KeyEvent.KEYCODE_BACKSLASH: return 49;
            case KeyEvent.KEYCODE_SEMICOLON: return 51;
            case KeyEvent.KEYCODE_APOSTROPHE: return 52;
            case KeyEvent.KEYCODE_GRAVE: return 53;
            case KeyEvent.KEYCODE_COMMA: return 54;
            case KeyEvent.KEYCODE_PERIOD: return 55;
            case KeyEvent.KEYCODE_SLASH: return 56;
            case KeyEvent.KEYCODE_INSERT: return 73;
            case KeyEvent.KEYCODE_MOVE_HOME: return 74;
            case KeyEvent.KEYCODE_PAGE_UP: return 75;
            case KeyEvent.KEYCODE_FORWARD_DEL: return 76;
            case KeyEvent.KEYCODE_MOVE_END: return 77;
            case KeyEvent.KEYCODE_PAGE_DOWN: return 78;
            case KeyEvent.KEYCODE_DPAD_RIGHT: return 79;
            case KeyEvent.KEYCODE_DPAD_LEFT: return 80;
            case KeyEvent.KEYCODE_DPAD_DOWN: return 81;
            case KeyEvent.KEYCODE_DPAD_UP: return 82;
            case KeyEvent.KEYCODE_SHIFT_LEFT: return 225;
            case KeyEvent.KEYCODE_SHIFT_RIGHT: return 229;
            case KeyEvent.KEYCODE_CTRL_LEFT: return 224;
            case KeyEvent.KEYCODE_CTRL_RIGHT: return 228;
            case KeyEvent.KEYCODE_ALT_LEFT: return 226;
            case KeyEvent.KEYCODE_ALT_RIGHT: return 230;
            default: return 0;
        }
    }

    @Override public boolean dispatchKeyEvent(KeyEvent event) {
        int code = scan(event.getKeyCode());
        if (code == 0) return super.dispatchKeyEvent(event);
        if (event.getRepeatCount() == 0) sendKey(code, event.getAction() == KeyEvent.ACTION_DOWN);
        return true;
    }

    private <T> void runOnEngine(Supplier<T> task, Consumer<T> result) {
        worker.post(() -> {
            T value = task.get();
            activity.runOnUiThread(() -> { if (!closed) result.accept(value); });
        });
    }

    public void inspect(Consumer<String> result) {
        runOnEngine(() -> hasSurface() ? "Frame " + frames + "     " + nativeInspect(handle) : "No scene", result);
    }

    public void inspectPlugins(Consumer<String> result) {
        runOnEngine(() -> handle == 0 ? "" : nativePlugins(), result);
    }

    public void inspectDiagnostics(Consumer<String> result) {
        runOnEngine(() -> handle == 0 ? "" : nativeDiagnostics(handle), result);
    }

    /** A scalar setting requested by this composition. Null denotes a failed read. */
    public static final class ProjectSetting {
        public final String section, name, type, value;
        private final NemoView owner;
        private final int index;

        private ProjectSetting(NemoView view, String[] fields, int i) {
            owner = view;
            index = i;
            section = fields[4 * i];
            name = fields[4 * i + 1];
            type = fields[4 * i + 2];
            value = fields[4 * i + 3];
        }
    }

    public void inspectSettings(Consumer<ProjectSetting[]> result) {
        runOnEngine(() -> {
            String[] fields = hasSurface() ? nativeSettings(handle) : null;
            ProjectSetting[] values = new ProjectSetting[fields == null ? 0 : fields.length / 4];
            for (int i = 0; i < values.length; ++i) values[i] = new ProjectSetting(this, fields, i);
            return values;
        }, result);
    }

    public void writeSetting(ProjectSetting setting, String text, Consumer<Boolean> result) {
        int token = generation;
        runOnEngine(() -> !closed && handle != 0 && token == attached && setting.owner == this &&
                text.length() <= 255 && text.indexOf(0) < 0 && nativeWriteSetting(handle, setting.index, text), result);
    }

    public void setOnContentReady(Consumer<Content> listener) {
        onContent = listener;
        if (content != null && listener != null) listener.accept(content);
    }

    public void setOnBreakpoint(Runnable listener) { onBreakpoint = listener; }
    public void setOnProjectRequested(Consumer<File> listener) { onProject = listener; }

    public static final class BehaviorPage {
        public final int node, parent, offset, total;
        public final String title;
        private final String[] labels;
        private final int[] navigation;

        private BehaviorPage(int offset, String[] labels, int[] navigation) {
            this.offset = offset;
            this.labels = labels;
            this.navigation = navigation;
            title = labels[0];
            node = navigation[0];
            parent = navigation[1];
            total = navigation[2];
        }

        public int size() { return labels.length - 1; }
        public String label(int row) { return labels[row + 1]; }
        public int target(int row) { return navigation[row + 3]; }
    }

    /** Read one page of child nodes and outgoing links. Zero lists top-level
     * scripts, -1 selects the current debug node. A stale ID returns null. */
    public void inspectBehavior(int id, int offset, Consumer<BehaviorPage> result) {
        runOnEngine(() -> {
            int[] navigation = new int[3 + 32];
            String[] labels = hasSurface() ? nativeGraph(handle, id, offset, navigation) : null;
            return labels == null ? null : new BehaviorPage(offset, labels, navigation);
        }, result);
    }

    private void pauseAtBreakpoint() {
        paused = true;
        stopAudio();
        clearInput();
        nativePause(handle);
        activity.runOnUiThread(() -> {
            Runnable listener = onBreakpoint;
            if (!closed && listener != null) listener.run();
        });
    }

    /** Use zero to clear. The condition counts visits to the specified node. */
    public void setBreakpoint(int object, int visit, Consumer<Boolean> result) {
        runOnEngine(() -> hasSurface() && object >= 0 && visit > 0 &&
                nativeDebug(handle, 0, object, visit), result);
    }

    public enum Step { FRAME, INTO, OVER, OUT }

    public void stepFrame() {
        step(Step.FRAME);
    }

    public void step(Step mode) {
        if (!paused) return;
        worker.post(() -> {
            if (closed || !paused || !foreground || !hasSurface()) return;
            if (mode != Step.FRAME && !nativeDebug(handle, mode.ordinal(), 0, 0)) return;
            if (!processFrame()) return;
            nativePause(handle);
            ++frames;
        });
    }

    @Override public boolean onTouchEvent(MotionEvent event) {
        if (!filename.isEmpty()) zoom.onTouchEvent(event);
        int action = event.getActionMasked();
        if (action == MotionEvent.ACTION_DOWN) requestFocus();
        if (action == MotionEvent.ACTION_POINTER_DOWN) action = MotionEvent.ACTION_DOWN;
        if (action == MotionEvent.ACTION_POINTER_UP) action = MotionEvent.ACTION_UP;
        if (action == MotionEvent.ACTION_MOVE) {
            for (int i = 0; i < event.getPointerCount(); ++i) touch(event, action, i);
        } else if (action <= MotionEvent.ACTION_CANCEL) touch(event, action, event.getActionIndex());
        return true;
    }

    private void touch(MotionEvent event, int action, int index) {
        int token = generation;
        int id = event.getPointerId(index);
        float x = event.getX(index), y = event.getY(index);
        worker.post(() -> {
            if (token == attached && ready()) {
                nativeTouch(handle, action, id, x, y);
                if (preview && action == MotionEvent.ACTION_MOVE) schedule();
            }
        });
    }

    private static native long nativeOpen();
    private static native String nativeError();
    private static native String nativeSetWindow(long handle, Surface surface, int format, int width, int height);
    private static native String nativeAttach(long handle, int width, int height,
                                               String module, String file, String[] paths);
    private static native void nativeDetach(long handle);
    private static native void nativeClose(long handle);
    private static native void nativePause(long handle);
    private static native boolean nativeWantsAudio(long handle);
    private static native void nativeSetAudible(long handle, boolean audible);
    private static native int nativeRedraw(long handle);
    private static native byte[] nativeCapture(long handle);
    private static native boolean nativeRestore(long handle, byte[] payload);
    private static native void nativeSelectSession(long handle);
    private static native int nativeFrame(long handle);
    private static native String nativeNextProject(long handle);
    private static native int nativeContent(long handle);
    private static native void nativeTouch(long handle, int action, int pointer, float x, float y);
    private static native void nativeKey(long handle, int scancode, boolean down);
    private static native void nativeCommitText(long handle, String text);
    private static native void nativeZoom(long handle, float scale);
    private static native String nativeInspect(long handle);
    private static native String nativePlugins();
    private static native String nativeDiagnostics(long handle);
    private static native String[] nativeSettings(long handle);
    private static native boolean nativeWriteSetting(long handle, int index, String text);
    private static native String[] nativeGraph(long handle, int node, int offset, int[] navigation);
    private static native boolean nativeDebug(long handle, int mode, int id, int visit);
}
