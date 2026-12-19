package org.nemo2.android;

import java.util.function.Consumer;
import static org.nemo2.android.PlaybackFocus.Change.*;

public final class PlaybackFocusTest {
    private static final class Driver implements PlaybackFocus.Driver {
        int requests, releases;
        boolean allow = true;
        Consumer<PlaybackFocus.Change> callback;

        @Override public boolean request(Consumer<PlaybackFocus.Change> cb) {
            requests++;
            callback = cb;
            return allow;
        }

        @Override public void abandon() {
            if (callback != null) releases++;
            callback = null;
        }
    }

    private static void check(boolean ok) {
        if (!ok) throw new AssertionError();
    }

    public static void main(String[] args) {
        Driver system = new Driver();
        PlaybackFocus focus = new PlaybackFocus(system);
        StringBuilder a = new StringBuilder(), b = new StringBuilder();
        Consumer<Boolean> left = active -> a.append(active ? '+' : '-');
        Consumer<Boolean> right = active -> b.append(active ? '+' : '-');
        focus.start(left);
        focus.start(left);
        focus.start(right);
        check(system.requests == 1);
        Consumer<PlaybackFocus.Change> first = system.callback;
        first.accept(INTERRUPTED);
        focus.stop(right);
        first.accept(GRANTED);
        check(a.toString().equals("+-+") && b.toString().equals("+--") && system.releases == 0);
        focus.stop(left);
        check(system.releases == 1);
        focus.start(right);
        first.accept(LOST);
        check(system.requests == 2 && b.toString().equals("+--+"));
        Consumer<PlaybackFocus.Change> second = system.callback;
        second.accept(LOST);
        second.accept(GRANTED);
        check(b.toString().equals("+--+-") && system.releases == 2);
        focus.stop(right);
        system.allow = false;
        focus.start(left);
        focus.start(left);
        check(a.toString().equals("+-+--") && system.requests == 3);
        focus.stop(left);
        System.out.println("Playback focus passed for two views, interruptions, stale callbacks and denial");
    }
}
