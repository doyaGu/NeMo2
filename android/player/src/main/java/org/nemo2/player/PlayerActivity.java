package org.nemo2.player;

import android.app.AlertDialog;
import android.view.Gravity;
import android.view.View;
import android.widget.Button;
import android.widget.EditText;
import android.widget.Toast;
import android.text.InputType;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import org.nemo2.android.ProjectActivity;
import org.nemo2.android.NemoView;
import org.nemo2.android.ProjectStore;

import java.io.File;
import java.io.IOException;
import java.util.ArrayList;

public final class PlayerActivity extends ProjectActivity {
    @Override protected String title() { return "NeMo2 Player"; }
    @Override protected String description() {
        return "Import a project with CMO or NMO files. Drag to rotate a model and pinch to zoom.";
    }
    @Override protected ArrayList<File> entries(File root) throws IOException {
        ArrayList<File> files = new ArrayList<>();
        ProjectStore.collect(root, files, ".cmo", ".nmo");
        return files;
    }
    @Override protected void controls(File file) {
        stage.setFitsSystemWindows(true);
        LinearLayout bar = new LinearLayout(this);
        bar.setBackgroundColor(0xdd0d1725);
        Button pause = button(view.isPaused() ? "Resume" : "Pause", () -> {});
        Button step = button("Frame", view::stepFrame);
        step.setEnabled(view.isPaused());
        pause.setOnClickListener(v -> {
            boolean paused = !step.isEnabled();
            view.setPaused(paused);
            step.setEnabled(paused);
            pause.setText(paused ? "Resume" : "Pause");
        });
        bar.addView(pause);
        bar.addView(step);
        view.setOnBreakpoint(() -> {
            step.setEnabled(true);
            pause.setText("Resume");
            view.inspect(info -> Toast.makeText(this, info.substring(0, Math.min(info.length(), 150)), Toast.LENGTH_SHORT).show());
        });
        Button debug = button("Debug", () -> {
            String[] actions = {"Step into", "Step over", "Step out", "Behavior graph", "Break on hit count", "Clear breakpoint", "Send text · OnTextInput"};
            new AlertDialog.Builder(this).setItems(actions, (d, i) -> {
                if (i < 3) {
                    if (!step.isEnabled()) pause.performClick();
                    view.step(NemoView.Step.values()[i + 1]);
                } else if (i == 3) graph(-1, 0);
                else if (i == 4) breakpoint(0);
                else if (i == 5) view.setBreakpoint(0, 1, ignored -> {});
                else if (view.isPaused()) Toast.makeText(this, "Resume the scene first.", Toast.LENGTH_SHORT).show();
                else view.promptText("Send text · OnTextInput", "", 4096, view::commitText);
            }).show();
        });
        bar.addView(debug);
        view.setOnContentReady(kind -> {
            if (kind == NemoView.Content.SCENE) return;
            step.setVisibility(View.GONE);
            debug.setVisibility(View.GONE);
            pause.setVisibility(View.GONE);
            if (view.isPaused()) view.setPaused(false);
            if (kind == NemoView.Content.NO_MESH) {
                Toast.makeText(this, "No visible mesh to preview. Open Objects to inspect the file.", Toast.LENGTH_LONG).show();
            }
        });
        bar.addView(button("Objects", () -> view.inspect(text -> report(file.getName(), text))));
        bar.addView(button("Project", () -> new AlertDialog.Builder(this).setTitle(file.getName())
                .setItems(new String[]{"Script settings", "Loaded plugins", "Diagnostics", "Reopen"}, (dialog, index) -> {
                    if (index == 0) settings();
                    else if (index == 1) view.inspectPlugins(text -> report("Loaded plugins", text));
                    else if (index == 2) view.inspectDiagnostics(text -> report("Diagnostics", text));
                    else confirmRestart();
                }).show()));
        bar.addView(button("Exit", () -> home(null)));
        for (int i = 0; i < bar.getChildCount(); ++i) {
            Button action = (Button)bar.getChildAt(i);
            action.setMinWidth(0);
            action.setMinimumWidth(0);
            action.setPadding(dp(12), 0, dp(12), 0);
        }
        stage.addView(bar, new FrameLayout.LayoutParams(-2, -2, Gravity.TOP | Gravity.END));
    }

    private void report(String title, String text) {
        ScrollView scroll = new ScrollView(this);
        TextView content = new TextView(this);
        content.setTextIsSelectable(true);
        content.setText(text);
        content.setPadding(dp(20), dp(12), dp(20), dp(12));
        scroll.addView(content);
        new AlertDialog.Builder(this).setTitle(title).setView(scroll).setPositiveButton("Close", null).show();
    }

    private void confirmRestart() {
        new AlertDialog.Builder(this).setTitle("Reopen project?")
                .setMessage("Reopen to apply startup settings. You will lose unsaved progress.")
                .setNegativeButton("Later", null).setPositiveButton("Reopen", (d, i) -> restartProject()).show();
    }

    private void settings() {
        view.inspectSettings(items -> {
            if (items.length == 0) {
                Toast.makeText(this, "Scripts have not requested any settings yet.", Toast.LENGTH_SHORT).show();
                return;
            }
            String[] rows = new String[items.length];
            for (int i = 0; i < items.length; ++i) {
                NemoView.ProjectSetting item = items[i];
                rows[i] = item.name + "  ·  " + item.type + "  ·  " +
                        (item.value == null ? "No value" : item.value) + "\n" + item.section;
            }
            new AlertDialog.Builder(this).setTitle("Script settings").setItems(rows, (d, i) -> {
                NemoView.ProjectSetting item = items[i];
                String type = item.type.equals("bool") ? "0 / 1" : item.type;
                view.promptText(item.name + "  ·  " + type, item.value == null ? "" : item.value, 255,
                        value -> view.writeSetting(item, value, ok -> {
                            if (ok) confirmRestart();
                            else Toast.makeText(this, "Invalid value or write failed", Toast.LENGTH_LONG).show();
                        }));
            }).setNegativeButton("Close", null).show();
        });
    }

    private void graph(int id, int offset) {
        view.inspectBehavior(id, offset, page -> {
            if (page == null) {
                Toast.makeText(this, "Behavior removed or debugging unavailable for this scene", Toast.LENGTH_SHORT).show();
                return;
            }
            ArrayList<String> rows = new ArrayList<>();
            for (int i = 0; i < page.size(); ++i) rows.add(page.label(i));
            if (page.total == 0) rows.add(page.node == 0 ? "No scripts" : "No child behaviors or links");
            int previous = rows.size();
            if (offset > 0) rows.add("Previous");
            if (offset + page.size() < page.total) rows.add("Next");
            String range = page.total > 32 ? "   " + (offset + 1) + "–" + (offset + page.size()) + " / " + page.total : "";
            AlertDialog.Builder dialog = new AlertDialog.Builder(this).setTitle(page.title + range)
                    .setItems(rows.toArray(new String[0]), (d, i) -> {
                        if (i < page.size()) {
                            int target = page.target(i);
                            if (target > 0) graph(target, 0);
                        } else if (i == previous && offset > 0) graph(page.node, Math.max(0, offset - 32));
                        else if (page.size() > 0) graph(page.node, offset + page.size());
                    }).setNegativeButton("Close", null);
            if (page.node != 0) {
                dialog.setNeutralButton("Parent", (d, i) -> graph(page.parent, 0));
                dialog.setPositiveButton("Set breakpoint", (d, i) -> breakpoint(page.node));
            }
            dialog.show();
        });
    }

    private void breakpoint(int selected) {
        LinearLayout fields = new LinearLayout(this);
        fields.setOrientation(LinearLayout.VERTICAL);
        EditText node = new EditText(this);
        node.setHint("Behavior object ID");
        node.setInputType(InputType.TYPE_CLASS_NUMBER);
        if (selected > 0) node.setText(Integer.toString(selected));
        fields.addView(node);
        EditText hit = new EditText(this);
        hit.setHint("Pause before hit number");
        hit.setText("1");
        hit.setInputType(InputType.TYPE_CLASS_NUMBER);
        fields.addView(hit);
        new AlertDialog.Builder(this).setTitle("Behavior breakpoint").setView(fields).setNegativeButton("Cancel", null)
                .setPositiveButton("OK", (dialog, which) -> {
                    try {
                        view.setBreakpoint(Integer.parseInt(node.getText().toString()),
                                Integer.parseInt(hit.getText().toString()), ok ->
                                    Toast.makeText(this, ok ? "Breakpoint updated" : "Invalid ID or debugging unavailable for this scene", Toast.LENGTH_SHORT).show());
                    } catch (NumberFormatException invalid) {
                        Toast.makeText(this, "Enter a number", Toast.LENGTH_SHORT).show();
                    }
                }).show();
    }
}
