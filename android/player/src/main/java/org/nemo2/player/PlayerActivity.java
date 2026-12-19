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
        return "导入含 CMO 或 NMO 的项目。预览模型时可拖动旋转，双指缩放。";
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
        Button pause = button(view.isPaused() ? "继续" : "暂停", () -> {});
        Button step = button("单帧", view::stepFrame);
        step.setEnabled(view.isPaused());
        pause.setOnClickListener(v -> {
            boolean paused = !step.isEnabled();
            view.setPaused(paused);
            step.setEnabled(paused);
            pause.setText(paused ? "继续" : "暂停");
        });
        bar.addView(pause);
        bar.addView(step);
        view.setOnBreakpoint(() -> {
            step.setEnabled(true);
            pause.setText("继续");
            view.inspect(info -> Toast.makeText(this, info.substring(0, Math.min(info.length(), 150)), Toast.LENGTH_SHORT).show());
        });
        Button debug = button("调试", () -> {
            String[] actions = {"步入", "步过", "步出", "行为图", "按执行次数设置断点", "清除断点", "发送文本 · OnTextInput"};
            new AlertDialog.Builder(this).setItems(actions, (d, i) -> {
                if (i < 3) {
                    if (!step.isEnabled()) pause.performClick();
                    view.step(NemoView.Step.values()[i + 1]);
                } else if (i == 3) graph(-1, 0);
                else if (i == 4) breakpoint(0);
                else if (i == 5) view.setBreakpoint(0, 1, ignored -> {});
                else if (view.isPaused()) Toast.makeText(this, "请先继续运行场景", Toast.LENGTH_SHORT).show();
                else view.promptText("发送文本 · OnTextInput", "", 4096, view::commitText);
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
                Toast.makeText(this, "没有可预览的三维网格，可在对象列表中查看内容", Toast.LENGTH_LONG).show();
            }
        });
        bar.addView(button("对象", () -> view.inspect(text -> report(file.getName(), text))));
        bar.addView(button("项目", () -> new AlertDialog.Builder(this).setTitle(file.getName())
                .setItems(new String[]{"脚本设置", "已加载插件", "运行诊断", "重新打开"}, (dialog, index) -> {
                    if (index == 0) settings();
                    else if (index == 1) view.inspectPlugins(text -> report("已加载插件", text));
                    else if (index == 2) view.inspectDiagnostics(text -> report("运行诊断", text));
                    else confirmRestart();
                }).show()));
        bar.addView(button("退出", () -> home(null)));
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
        new AlertDialog.Builder(this).setTitle(title).setView(scroll).setPositiveButton("关闭", null).show();
    }

    private void confirmRestart() {
        new AlertDialog.Builder(this).setTitle("重新打开项目？")
                .setMessage("启动时读取的设置将在重新打开后生效。未保存的运行进度会丢失。")
                .setNegativeButton("稍后", null).setPositiveButton("重新打开", (d, i) -> restartProject()).show();
    }

    private void settings() {
        view.inspectSettings(items -> {
            if (items.length == 0) {
                Toast.makeText(this, "脚本还没有读取可配置的设置", Toast.LENGTH_SHORT).show();
                return;
            }
            String[] rows = new String[items.length];
            for (int i = 0; i < items.length; ++i) {
                NemoView.ProjectSetting item = items[i];
                rows[i] = item.name + "  ·  " + item.type + "  ·  " +
                        (item.value == null ? "未读取到值" : item.value) + "\n" + item.section;
            }
            new AlertDialog.Builder(this).setTitle("脚本设置").setItems(rows, (d, i) -> {
                NemoView.ProjectSetting item = items[i];
                String type = item.type.equals("bool") ? "0 / 1" : item.type;
                view.promptText(item.name + "  ·  " + type, item.value == null ? "" : item.value, 255,
                        value -> view.writeSetting(item, value, ok -> {
                            if (ok) confirmRestart();
                            else Toast.makeText(this, "值的类型、长度或写入结果无效", Toast.LENGTH_LONG).show();
                        }));
            }).setNegativeButton("关闭", null).show();
        });
    }

    private void graph(int id, int offset) {
        view.inspectBehavior(id, offset, page -> {
            if (page == null) {
                Toast.makeText(this, "行为已移除或当前场景不支持调试", Toast.LENGTH_SHORT).show();
                return;
            }
            ArrayList<String> rows = new ArrayList<>();
            for (int i = 0; i < page.size(); ++i) rows.add(page.label(i));
            if (page.total == 0) rows.add(page.node == 0 ? "没有脚本" : "没有子行为或连线");
            int previous = rows.size();
            if (offset > 0) rows.add("上一页");
            if (offset + page.size() < page.total) rows.add("下一页");
            String range = page.total > 32 ? "   " + (offset + 1) + "–" + (offset + page.size()) + " / " + page.total : "";
            AlertDialog.Builder dialog = new AlertDialog.Builder(this).setTitle(page.title + range)
                    .setItems(rows.toArray(new String[0]), (d, i) -> {
                        if (i < page.size()) {
                            int target = page.target(i);
                            if (target > 0) graph(target, 0);
                        } else if (i == previous && offset > 0) graph(page.node, Math.max(0, offset - 32));
                        else if (page.size() > 0) graph(page.node, offset + page.size());
                    }).setNegativeButton("关闭", null);
            if (page.node != 0) {
                dialog.setNeutralButton("上级", (d, i) -> graph(page.parent, 0));
                dialog.setPositiveButton("设断点", (d, i) -> breakpoint(page.node));
            }
            dialog.show();
        });
    }

    private void breakpoint(int selected) {
        LinearLayout fields = new LinearLayout(this);
        fields.setOrientation(LinearLayout.VERTICAL);
        EditText node = new EditText(this);
        node.setHint("行为对象 ID");
        node.setInputType(InputType.TYPE_CLASS_NUMBER);
        if (selected > 0) node.setText(Integer.toString(selected));
        fields.addView(node);
        EditText hit = new EditText(this);
        hit.setHint("第几次执行前暂停");
        hit.setText("1");
        hit.setInputType(InputType.TYPE_CLASS_NUMBER);
        fields.addView(hit);
        new AlertDialog.Builder(this).setTitle("行为断点").setView(fields).setNegativeButton("取消", null)
                .setPositiveButton("确定", (dialog, which) -> {
                    try {
                        view.setBreakpoint(Integer.parseInt(node.getText().toString()),
                                Integer.parseInt(hit.getText().toString()), ok ->
                                    Toast.makeText(this, ok ? "断点已更新" : "无效 ID 或当前场景不支持调试", Toast.LENGTH_SHORT).show());
                    } catch (NumberFormatException invalid) {
                        Toast.makeText(this, "请输入数字", Toast.LENGTH_SHORT).show();
                    }
                }).show();
    }
}
