package org.nemo2.android;

import android.content.Context;
import android.media.AudioAttributes;
import android.media.AudioFocusRequest;
import android.media.AudioManager;
import android.os.Handler;
import android.util.Log;

import java.util.function.Consumer;

final class SystemAudioFocus implements PlaybackFocus.Driver {
    private final AudioManager manager;
    private final Handler worker;
    private AudioFocusRequest current;

    SystemAudioFocus(Context context, Handler worker) {
        manager = context.getApplicationContext().getSystemService(AudioManager.class);
        this.worker = worker;
    }

    @Override public boolean request(Consumer<PlaybackFocus.Change> listener) {
        if (manager == null) return false;
        AudioAttributes game = new AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_GAME)
                .setContentType(AudioAttributes.CONTENT_TYPE_MUSIC).build();
        current = new AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN)
                .setAudioAttributes(game).setWillPauseWhenDucked(true)
                .setOnAudioFocusChangeListener(change -> {
                    Log.d("NeMo2", "Audio focus change " + change);
                    if (change == AudioManager.AUDIOFOCUS_GAIN) listener.accept(PlaybackFocus.Change.GRANTED);
                    else if (change == AudioManager.AUDIOFOCUS_LOSS) listener.accept(PlaybackFocus.Change.LOST);
                    else listener.accept(PlaybackFocus.Change.INTERRUPTED);
                }, worker).build();
        int result = manager.requestAudioFocus(current);
        Log.d("NeMo2", "Audio focus request " + result);
        if (result == AudioManager.AUDIOFOCUS_REQUEST_GRANTED) return true;
        current = null;
        return false;
    }

    @Override public void abandon() {
        if (current == null) return;
        manager.abandonAudioFocusRequest(current);
        current = null;
        Log.d("NeMo2", "Audio focus released");
    }
}
