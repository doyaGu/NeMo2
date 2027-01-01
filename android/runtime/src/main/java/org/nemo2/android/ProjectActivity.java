package org.nemo2.android;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.graphics.Color;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.view.Gravity;
import android.view.View;
import android.widget.Button;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.window.OnBackInvokedCallback;
import android.window.OnBackInvokedDispatcher;

import java.io.File;
import java.io.IOException;
import java.util.ArrayList;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

/** Optional single-project shell. Applications define validation, entry selection and controls. */
public abstract class ProjectActivity extends Activity {
    private static final int ZIP = 41, TREE = 42;
    private final ExecutorService imports = Executors.newSingleThreadExecutor();
    private Future<?> pending;
    private ProjectStore store;
    private OnBackInvokedCallback projectBack;
    private boolean foreground;
    private long request;
    private File activeRoot, activeEntry;
    private static final String PROJECT = "nemo.project", ENTRY = "nemo.entry", PAUSED = "nemo.paused";

    private static final class RunningProject {
        final File root, entry;
        final NemoView.Retained session;
        RunningProject(File root, File entry, NemoView.Retained session) {
            this.root = root;
            this.entry = entry;
            this.session = session;
        }
    }
    protected NemoView view;
    protected FrameLayout stage;

    protected abstract String title();
    protected String projectLibrary() { return ""; }
    protected File contentRoot(File root, File entry) { return root; }
    protected abstract ArrayList<File> entries(File root) throws IOException;
    protected boolean openOnStart() { return false; }
    protected void homeOptions(LinearLayout panel) {}
    protected FrameLayout createStage() { return new FrameLayout(this); }
    protected void controls(File file) {}
    protected void releaseControls() {}
    protected String description() { return "Import a ZIP file or a project folder. Files are copied to private app storage."; }
    protected File saves(File root, File file) {
        return ProjectStore.saves(getFilesDir(), root, file);
    }

    @Override protected void onCreate(Bundle state) {
        super.onCreate(state);
        store = new ProjectStore(new File(getFilesDir(), "projects"));
        Object previous = getLastNonConfigurationInstance();
        if (previous instanceof RunningProject) {
            RunningProject project = (RunningProject)previous;
            launch(project.root, project.entry, project.session, false);
            return;
        }
        if (state != null && state.containsKey(ENTRY)) {
            recover(state.getString(PROJECT), state.getString(ENTRY), state.getBoolean(PAUSED));
            return;
        }
        if (state == null && openOnStart()) home(null, true);
        else home(null);
    }

    @Override public Object onRetainNonConfigurationInstance() {
        if (view == null) return null;
        releaseControls();
        RunningProject project = new RunningProject(activeRoot, activeEntry, view.retain());
        view = null;
        return project;
    }

    @Override protected void onSaveInstanceState(Bundle state) {
        super.onSaveInstanceState(state);
        if (view == null || activeEntry == null) return;
        state.putString(PROJECT, activeRoot.getName());
        state.putString(ENTRY, activeRoot.toURI().relativize(activeEntry.toURI()).getPath());
        state.putBoolean(PAUSED, view.isPaused());
    }

    // A restored task without a retained object has lost its process. Never
    // open a path directly from saved state or guess a replacement project.
    private void recover(String version, String entry, boolean paused) {
        long token = ++request;
        setContentView(label("Reopening project…", 18, Color.WHITE));
        pending = imports.submit(() -> {
            try {
                File root = store.current();
                if (root == null || !root.getName().equals(version)) throw new IOException("The imported project has changed.");
                for (File file : entries(root)) {
                    if (!root.toURI().relativize(file.toURI()).getPath().equals(entry)) continue;
                    runOnUiThread(() -> {
                        if (token != request) return;
                        launch(root, file, null, paused);
                        if (view != null) android.widget.Toast.makeText(this,
                                "Android ended the previous session. The project has reopened.", android.widget.Toast.LENGTH_LONG).show();
                    });
                    return;
                }
                throw new IOException("The original entry is missing.");
            } catch (IOException | RuntimeException failure) {
                runOnUiThread(() -> { if (token == request) home(failure.getMessage()); });
            }
        });
    }

    protected int dp(int size) { return Math.round(size * getResources().getDisplayMetrics().density); }

    protected Button button(String name, Runnable click) {
        Button button = new Button(this);
        button.setText(name);
        button.setAllCaps(false);
        button.setOnClickListener(v -> click.run());
        return button;
    }

    private TextView label(String name, int size, int color) {
        TextView label = new TextView(this);
        label.setText(name);
        label.setTextSize(size);
        label.setTextColor(color);
        label.setGravity(Gravity.CENTER);
        label.setPadding(dp(12), dp(6), dp(12), dp(6));
        return label;
    }

    private void closeScene() {
        if (Build.VERSION.SDK_INT >= 33 && projectBack != null) {
            getOnBackInvokedDispatcher().unregisterOnBackInvokedCallback(projectBack);
            projectBack = null;
        }
        if (view != null) {
            releaseControls();
            view.close();
            view = null;
        }
        stage = null;
        activeRoot = activeEntry = null;
    }

    protected void home(String message) {
        home(message, false);
    }

    private void home(String message, boolean autoOpen) {
        ++request;
        closeScene();
        Runnable open = null;
        try {
            File active = store.current();
            if (autoOpen && active != null) {
                select(active);
                return;
            }
            if (active != null) open = () -> select(active);
        } catch (IOException error) { message = error.getMessage(); }
        setContentView(createHome(open, () -> browse(ZIP), () -> browse(TREE), message));
    }

    protected View createHome(Runnable open, Runnable zip, Runnable folder, String message) {
        LinearLayout panel = new LinearLayout(this);
        panel.setGravity(Gravity.CENTER);
        panel.setBackgroundColor(0xff0d1725);
        panel.setOrientation(LinearLayout.VERTICAL);
        panel.addView(label(title(), 30, Color.WHITE));
        panel.addView(label(description(), 15, 0xffb1ccda));
        if (open != null) panel.addView(button("Open imported project", open), dp(270), dp(54));
        LinearLayout buttons = new LinearLayout(this);
        buttons.setGravity(Gravity.CENTER);
        buttons.addView(button("Choose ZIP", zip), dp(135), dp(54));
        buttons.addView(button("Choose folder", folder), dp(135), dp(54));
        panel.addView(buttons);
        homeOptions(panel);
        if (message != null) panel.addView(label(message, 14, 0xffffbd81));
        return panel;
    }

    private void browse(int type) {
        Intent intent = new Intent(type == ZIP ? Intent.ACTION_OPEN_DOCUMENT : Intent.ACTION_OPEN_DOCUMENT_TREE);
        if (type == ZIP) intent.addCategory(Intent.CATEGORY_OPENABLE).setType("*/*");
        startActivityForResult(intent, type);
    }

    @Override protected void onActivityResult(int code, int result, Intent data) {
        super.onActivityResult(code, result, data);
        if (result != RESULT_OK || data == null || data.getData() == null || (code != ZIP && code != TREE)) return;
        Uri uri = data.getData();
        long token = ++request;
        TextView status = label("Copying and checking project…\nPress Back to cancel", 18, Color.WHITE);
        status.setBackgroundColor(0xff0d1725);
        setContentView(status);
        pending = imports.submit(() -> {
            try {
                ArrayList<File> files = new ArrayList<>();
                File project = store.install(uri.toString(), new DocumentSource(getContentResolver(), uri), root -> {
                    files.addAll(entries(root));
                    if (files.isEmpty()) throw new IOException("No playable project found");
                });
                showEntries(token, project, files);
            } catch (IOException | RuntimeException failure) {
                runOnUiThread(() -> { if (token == request) home("Import failed · " + failure.getMessage()); });
            }
        });
    }

    private void select(File root) {
        long token = ++request;
        pending = imports.submit(() -> {
            try {
                ArrayList<File> files = entries(root);
                if (files.isEmpty()) throw new IOException("No entry found");
                showEntries(token, root, files);
            } catch (IOException error) {
                runOnUiThread(() -> { if (token == request) home(error.getMessage()); });
            }
        });
    }

    private void showEntries(long token, File root, ArrayList<File> files) {
        if (files.size() == 1) {
            runOnUiThread(() -> { if (token == request) launch(root, files.get(0)); });
            return;
        }
        files.sort((a, b) -> a.getPath().compareToIgnoreCase(b.getPath()));
        String[] names = new String[files.size()];
        for (int i = 0; i < files.size(); ++i) names[i] = files.get(i).getPath().substring(root.getPath().length() + 1);
        runOnUiThread(() -> {
            if (token != request) return;
            new AlertDialog.Builder(this).setTitle("Select an entry").setItems(names,
                    (dialog, index) -> launch(root, files.get(index))).setOnCancelListener(d -> home(null)).show();
        });
    }

    private void launch(File root, File file) {
        launch(root, file, null, false);
    }

    protected final void restartProject() {
        switchProject(activeEntry);
    }

    private void switchProject(File entry) {
        if (view == null) return;
        File root = activeRoot;
        closeScene();
        launch(root, entry);
    }

    private void launch(File root, File file, NemoView.Retained session, boolean paused) {
        try {
            stage = createStage();
            if (session != null) {
                view = session.attach(this, this::home);
            } else {
                File content = contentRoot(root, file);
                File[] folders = ProjectStore.resourceFolders(content, file.getParentFile());
                view = NemoView.composition(this, file, content, saves(root, file), folders, projectLibrary(), this::home);
                if (paused) view.setPaused(true);
            }
            activeRoot = root;
            activeEntry = file;
            view.setOnProjectRequested(this::switchProject);
            stage.addView(view);
            controls(file);
            setContentView(stage);
            if (Build.VERSION.SDK_INT >= 33) {
                projectBack = this::onProjectBack;
                getOnBackInvokedDispatcher().registerOnBackInvokedCallback(
                        OnBackInvokedDispatcher.PRIORITY_DEFAULT, projectBack);
            }
            view.requestFocus();
            view.setForeground(foreground);
        } catch (IOException error) { home(error.getMessage()); }
        finally { if (session != null) session.close(); }
    }

    protected void onProjectBack() { home(null); }

    @Override public void onBackPressed() {
        if (view != null) onProjectBack();
        else if (pending != null && !pending.isDone()) {
            pending.cancel(true);
            home("Canceled");
        } else super.onBackPressed();
    }

    @Override protected void onResume() {
        super.onResume();
        foreground = true;
        if (view != null) view.setForeground(true);
    }

    @Override public void onWindowFocusChanged(boolean hasFocus) {
        super.onWindowFocusChanged(hasFocus);
        if (!hasFocus && view != null) releaseControls();
    }

    @Override protected void onPause() {
        foreground = false;
        if (view != null) {
            releaseControls();
            view.setForeground(false);
        }
        super.onPause();
    }

    @Override protected void onDestroy() {
        ++request;
        imports.shutdownNow();
        closeScene();
        super.onDestroy();
    }
}
