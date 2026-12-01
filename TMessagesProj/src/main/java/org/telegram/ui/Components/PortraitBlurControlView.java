package org.telegram.ui.Components;

import static org.telegram.messenger.AndroidUtilities.dp;

import android.animation.ValueAnimator;
import android.content.Context;
import android.content.SharedPreferences;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.RectF;
import android.graphics.Typeface;
import android.view.HapticFeedbackConstants;
import android.view.MotionEvent;
import android.view.View;
import android.view.animation.DecelerateInterpolator;

import androidx.annotation.Nullable;

import java.util.Locale;

/**
 * Compact iPhone-style Portrait Blur pill control with toggle button and f/1.4 - f/5.6 slider.
 * Self-contained vector Canvas drawing; requires no XML layouts or drawable resources.
 */
public final class PortraitBlurControlView extends View {

    public interface Listener {
        void onPortraitBlurChanged(boolean enabled, float strength);
    }

    private static final String PREFS_NAME = "portrait_blur_prefs";
    private static final String KEY_ENABLED = "portrait_blur_enabled";
    private static final String KEY_STRENGTH = "portrait_blur_strength";

    private static final int ACCENT_YELLOW = 0xFFFFD60A;
    private static final int COLLAPSED_WIDTH_DP = 44;
    private static final int EXPANDED_WIDTH_DP = 240;
    private static final int HEIGHT_DP = 44;

    private final SharedPreferences prefs;
    private final Paint bgPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint borderPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint iconPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint textPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint trackBgPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint trackFillPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint thumbPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint thumbShadowPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final RectF pillRect = new RectF();

    private Listener listener;
    private boolean blurEnabled;
    private float blurStrength;
    private float expandProgress;
    private ValueAnimator expandAnimator;

    private boolean trackingToggle;
    private boolean draggingSlider;
    private int lastHapticStep = -1;

    public PortraitBlurControlView(Context context) {
        super(context);
        prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE);
        blurEnabled = prefs.getBoolean(KEY_ENABLED, false);
        blurStrength = clamp01(prefs.getFloat(KEY_STRENGTH, 0.65f));
        expandProgress = blurEnabled ? 1f : 0f;

        bgPaint.setColor(Color.argb(175, 22, 22, 26));
        bgPaint.setStyle(Paint.Style.FILL);

        borderPaint.setColor(Color.argb(58, 255, 255, 255));
        borderPaint.setStyle(Paint.Style.STROKE);
        borderPaint.setStrokeWidth(dp(1));

        iconPaint.setStyle(Paint.Style.STROKE);
        iconPaint.setStrokeWidth(dp(1.75f));
        iconPaint.setStrokeCap(Paint.Cap.ROUND);
        iconPaint.setStrokeJoin(Paint.Join.ROUND);

        textPaint.setColor(ACCENT_YELLOW);
        textPaint.setTextSize(dp(12));
        textPaint.setTypeface(Typeface.create(Typeface.DEFAULT, Typeface.BOLD));
        textPaint.setTextAlign(Paint.Align.CENTER);

        trackBgPaint.setColor(Color.argb(72, 255, 255, 255));
        trackBgPaint.setStyle(Paint.Style.STROKE);
        trackBgPaint.setStrokeWidth(dp(3));
        trackBgPaint.setStrokeCap(Paint.Cap.ROUND);

        trackFillPaint.setColor(ACCENT_YELLOW);
        trackFillPaint.setStyle(Paint.Style.STROKE);
        trackFillPaint.setStrokeWidth(dp(3));
        trackFillPaint.setStrokeCap(Paint.Cap.ROUND);

        thumbPaint.setColor(Color.WHITE);
        thumbPaint.setStyle(Paint.Style.FILL);

        thumbShadowPaint.setColor(Color.argb(85, 0, 0, 0));
        thumbShadowPaint.setStyle(Paint.Style.FILL);

        setClickable(true);
    }

    public void setListener(@Nullable Listener listener) {
        this.listener = listener;
    }

    public boolean isBlurEnabled() {
        return blurEnabled;
    }

    public float getBlurStrength() {
        return blurStrength;
    }

    public void setBlurState(boolean enabled, float strength, boolean animate) {
        blurEnabled = enabled;
        blurStrength = clamp01(strength);
        savePrefs();
        animateExpand(enabled, animate);
        invalidate();
    }

    @Override
    protected void onMeasure(int widthMeasureSpec, int heightMeasureSpec) {
        setMeasuredDimension(dp(EXPANDED_WIDTH_DP), dp(HEIGHT_DP));
    }

    @Override
    protected void onDraw(Canvas canvas) {
        int w = getWidth();
        int h = getHeight();
        if (w <= 0 || h <= 0) return;

        float collapsedW = dp(COLLAPSED_WIDTH_DP);
        float expandedW = w;
        float currentW = collapsedW + (expandedW - collapsedW) * expandProgress;
        float left = (w - currentW) * 0.5f;
        float right = left + currentW;
        float inset = dp(1);
        float radius = (h - inset * 2f) * 0.5f;

        pillRect.set(left + inset, inset, right - inset, h - inset);
        canvas.drawRoundRect(pillRect, radius, radius, bgPaint);

        borderPaint.setColor(blurEnabled
                ? Color.argb(120, 255, 214, 10)
                : Color.argb(58, 255, 255, 255));
        canvas.drawRoundRect(pillRect, radius, radius, borderPaint);

        float iconCx = left + collapsedW * 0.5f;
        float iconCy = h * 0.5f;
        drawApertureIcon(canvas, iconCx, iconCy, dp(9.5f), blurEnabled ? ACCENT_YELLOW : Color.WHITE);

        if (expandProgress > 0.08f) {
            float contentAlpha = clamp01((expandProgress - 0.15f) / 0.85f);
            int alpha255 = Math.round(contentAlpha * 255f);

            float fStop = 5.6f - blurStrength * 4.2f;
            String label = String.format(Locale.US, "f/%.1f", fStop);
            float labelCx = left + dp(68);
            Paint.FontMetrics fm = textPaint.getFontMetrics();
            float textBaseline = h * 0.5f - (fm.ascent + fm.descent) * 0.5f;
            textPaint.setAlpha(alpha255);
            canvas.drawText(label, labelCx, textBaseline, textPaint);

            float sliderLeft = left + dp(96);
            float sliderRight = right - dp(16);
            if (sliderRight > sliderLeft + dp(8)) {
                float cy = h * 0.5f;
                trackBgPaint.setAlpha(Math.round(contentAlpha * 72f));
                canvas.drawLine(sliderLeft, cy, sliderRight, cy, trackBgPaint);

                float thumbX = sliderLeft + (sliderRight - sliderLeft) * blurStrength;
                trackFillPaint.setAlpha(alpha255);
                canvas.drawLine(sliderLeft, cy, thumbX, cy, trackFillPaint);

                float thumbRadius = dp(draggingSlider ? 8.5f : 7.2f);
                thumbShadowPaint.setAlpha(Math.round(contentAlpha * 85f));
                canvas.drawCircle(thumbX, cy + dp(1), thumbRadius + dp(0.8f), thumbShadowPaint);
                thumbPaint.setAlpha(alpha255);
                canvas.drawCircle(thumbX, cy, thumbRadius, thumbPaint);
            }
        }
    }

    private void drawApertureIcon(Canvas canvas, float cx, float cy, float r, int color) {
        iconPaint.setColor(color);
        iconPaint.setStrokeWidth(dp(1.65f));
        canvas.drawCircle(cx, cy, r, iconPaint);

        float innerR = r * 0.38f;
        iconPaint.setStrokeWidth(dp(1.35f));
        for (int i = 0; i < 6; i++) {
            double angle = Math.toRadians(i * 60.0 - 15.0);
            double bladeAngle = angle + Math.toRadians(52.0);
            float x1 = cx + (float) (Math.cos(angle) * innerR);
            float y1 = cy + (float) (Math.sin(angle) * innerR);
            float x2 = cx + (float) (Math.cos(bladeAngle) * (r * 0.94f));
            float y2 = cy + (float) (Math.sin(bladeAngle) * (r * 0.94f));
            canvas.drawLine(x1, y1, x2, y2, iconPaint);
        }
    }

    @Override
    public boolean onTouchEvent(MotionEvent event) {
        if (!isEnabled() || getAlpha() < 0.05f) {
            return false;
        }
        int w = getWidth();
        float collapsedW = dp(COLLAPSED_WIDTH_DP);
        float currentW = collapsedW + (w - collapsedW) * expandProgress;
        float pillLeft = (w - currentW) * 0.5f;
        float pillRight = pillLeft + currentW;
        float x = event.getX();

        switch (event.getActionMasked()) {
            case MotionEvent.ACTION_DOWN:
                if (x < pillLeft - dp(6) || x > pillRight + dp(6)) {
                    return false;
                }
                if (getParent() != null) {
                    getParent().requestDisallowInterceptTouchEvent(true);
                }
                if (!blurEnabled || x <= pillLeft + dp(46)) {
                    trackingToggle = true;
                    draggingSlider = false;
                } else {
                    trackingToggle = false;
                    draggingSlider = true;
                    lastHapticStep = Math.round(blurStrength * 4f);
                    updateStrengthFromX(x, pillLeft, pillRight);
                }
                invalidate();
                return true;

            case MotionEvent.ACTION_MOVE:
                if (draggingSlider) {
                    updateStrengthFromX(x, pillLeft, pillRight);
                    return true;
                }
                return trackingToggle;

            case MotionEvent.ACTION_UP:
                if (trackingToggle && x >= pillLeft - dp(8) && x <= pillLeft + dp(52)) {
                    toggleBlur();
                }
                if (draggingSlider) {
                    savePrefs();
                }
                trackingToggle = false;
                draggingSlider = false;
                invalidate();
                return true;

            case MotionEvent.ACTION_CANCEL:
                trackingToggle = false;
                draggingSlider = false;
                invalidate();
                return true;

            default:
                return super.onTouchEvent(event);
        }
    }

    private void toggleBlur() {
        blurEnabled = !blurEnabled;
        performHapticFeedback(HapticFeedbackConstants.KEYBOARD_TAP);
        savePrefs();
        animateExpand(blurEnabled, true);
        if (listener != null) {
            listener.onPortraitBlurChanged(blurEnabled, blurStrength);
        }
    }

    private void updateStrengthFromX(float x, float pillLeft, float pillRight) {
        float sliderLeft = pillLeft + dp(96);
        float sliderRight = pillRight - dp(16);
        if (sliderRight <= sliderLeft) return;
        float newStrength = clamp01((x - sliderLeft) / (sliderRight - sliderLeft));
        if (Math.abs(newStrength - blurStrength) < 0.002f) return;
        blurStrength = newStrength;

        int step = Math.round(blurStrength * 4f);
        if (step != lastHapticStep) {
            lastHapticStep = step;
            performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK);
        }
        invalidate();
        if (listener != null) {
            listener.onPortraitBlurChanged(blurEnabled, blurStrength);
        }
    }

    private void animateExpand(boolean expand, boolean animate) {
        if (expandAnimator != null) {
            expandAnimator.cancel();
            expandAnimator = null;
        }
        float target = expand ? 1f : 0f;
        if (!animate) {
            expandProgress = target;
            invalidate();
            return;
        }
        expandAnimator = ValueAnimator.ofFloat(expandProgress, target);
        expandAnimator.setDuration(220L);
        expandAnimator.setInterpolator(new DecelerateInterpolator());
        expandAnimator.addUpdateListener(animation -> {
            expandProgress = (float) animation.getAnimatedValue();
            invalidate();
        });
        expandAnimator.start();
    }

    private void savePrefs() {
        prefs.edit()
                .putBoolean(KEY_ENABLED, blurEnabled)
                .putFloat(KEY_STRENGTH, blurStrength)
                .apply();
    }

    private static float clamp01(float value) {
        return Math.max(0f, Math.min(1f, value));
    }
}
