package org.telegram.ui.Components;

import static org.telegram.messenger.AndroidUtilities.dp;

import android.animation.ValueAnimator;
import android.content.Context;
import android.content.SharedPreferences;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.LinearGradient;
import android.graphics.Paint;
import android.graphics.RectF;
import android.graphics.Shader;
import android.graphics.Typeface;
import android.view.HapticFeedbackConstants;
import android.view.MotionEvent;
import android.view.View;
import android.view.animation.DecelerateInterpolator;
import android.view.animation.OvershootInterpolator;

import androidx.annotation.Nullable;

import java.util.Locale;

/**
 * Monochrome white frosted-glass Portrait Blur pill control with animated aperture button,
 * optical f/4.0 - f/1.4 readout, and tactile camera-style tick slider.
 * Self-contained vector Canvas drawing; requires no XML layouts or drawable resources.
 */
public final class PortraitBlurControlView extends View {

    public interface Listener {
        void onPortraitBlurChanged(boolean enabled, float strength);
    }

    private static final String PREFS_NAME = "portrait_blur_prefs";
    private static final String KEY_ENABLED = "portrait_blur_enabled";
    private static final String KEY_STRENGTH = "portrait_blur_strength";

    private static final int COLLAPSED_WIDTH_DP = 44;
    private static final int EXPANDED_WIDTH_DP = 256;
    private static final int HEIGHT_DP = 44;
    private static final int TICK_COUNT = 13;

    private final SharedPreferences prefs;
    private final Paint bgPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint glassSheenPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint borderPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint toggleHaloPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint dividerPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint iconPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint textPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint tickPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint trackBgPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint trackFillPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint thumbHaloPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint thumbShadowPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint thumbPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint thumbInnerDotPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final RectF pillRect = new RectF();

    private Listener listener;
    private boolean blurEnabled;
    private float blurStrength;
    private float expandProgress;
    private float dragProgress;
    private ValueAnimator expandAnimator;
    private ValueAnimator dragAnimator;

    private boolean trackingToggle;
    private boolean draggingSlider;
    private int lastHapticStep = -1;

    public PortraitBlurControlView(Context context) {
        super(context);
        prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE);
        blurEnabled = prefs.getBoolean(KEY_ENABLED, false);
        blurStrength = clamp01(prefs.getFloat(KEY_STRENGTH, 0.55f));
        expandProgress = blurEnabled ? 1f : 0f;

        bgPaint.setColor(Color.argb(176, 18, 20, 24));
        bgPaint.setStyle(Paint.Style.FILL);

        glassSheenPaint.setStyle(Paint.Style.FILL);

        borderPaint.setStyle(Paint.Style.STROKE);
        borderPaint.setStrokeWidth(dp(1));

        toggleHaloPaint.setColor(Color.WHITE);
        toggleHaloPaint.setStyle(Paint.Style.FILL);

        dividerPaint.setColor(Color.WHITE);
        dividerPaint.setStyle(Paint.Style.STROKE);
        dividerPaint.setStrokeWidth(dp(1));
        dividerPaint.setStrokeCap(Paint.Cap.ROUND);

        iconPaint.setStyle(Paint.Style.STROKE);
        iconPaint.setStrokeCap(Paint.Cap.ROUND);
        iconPaint.setStrokeJoin(Paint.Join.ROUND);

        textPaint.setColor(Color.WHITE);
        textPaint.setTextSize(dp(12.5f));
        textPaint.setTypeface(Typeface.create(Typeface.DEFAULT, Typeface.BOLD));
        textPaint.setTextAlign(Paint.Align.CENTER);
        textPaint.setFontFeatureSettings("tnum");

        tickPaint.setColor(Color.WHITE);
        tickPaint.setStyle(Paint.Style.STROKE);
        tickPaint.setStrokeCap(Paint.Cap.ROUND);

        trackBgPaint.setColor(Color.WHITE);
        trackBgPaint.setStyle(Paint.Style.STROKE);
        trackBgPaint.setStrokeWidth(dp(2.6f));
        trackBgPaint.setStrokeCap(Paint.Cap.ROUND);

        trackFillPaint.setColor(Color.WHITE);
        trackFillPaint.setStyle(Paint.Style.STROKE);
        trackFillPaint.setStrokeWidth(dp(3.0f));
        trackFillPaint.setStrokeCap(Paint.Cap.ROUND);

        thumbHaloPaint.setColor(Color.WHITE);
        thumbHaloPaint.setStyle(Paint.Style.FILL);

        thumbShadowPaint.setColor(Color.argb(105, 0, 0, 0));
        thumbShadowPaint.setStyle(Paint.Style.FILL);

        thumbPaint.setColor(Color.WHITE);
        thumbPaint.setStyle(Paint.Style.FILL);

        thumbInnerDotPaint.setColor(Color.argb(45, 20, 22, 26));
        thumbInnerDotPaint.setStyle(Paint.Style.FILL);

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
    protected void onSizeChanged(int w, int h, int oldw, int oldh) {
        super.onSizeChanged(w, h, oldw, oldh);
        if (h > 0) {
            glassSheenPaint.setShader(new LinearGradient(
                    0f,
                    0f,
                    0f,
                    h,
                    new int[]{
                            Color.argb(40, 255, 255, 255),
                            Color.argb(10, 255, 255, 255),
                            Color.argb(0, 255, 255, 255)
                    },
                    new float[]{0f, 0.48f, 1f},
                    Shader.TileMode.CLAMP
            ));
        }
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
        canvas.drawRoundRect(pillRect, radius, radius, glassSheenPaint);

        int borderAlpha = Math.round(74f + 82f * expandProgress);
        borderPaint.setColor(Color.argb(borderAlpha, 255, 255, 255));
        canvas.drawRoundRect(pillRect, radius, radius, borderPaint);

        float iconCx = left + collapsedW * 0.5f;
        float iconCy = h * 0.5f;
        if (expandProgress > 0.01f) {
            toggleHaloPaint.setAlpha(Math.round(38f * expandProgress));
            canvas.drawCircle(iconCx, iconCy, dp(16.5f), toggleHaloPaint);
        } else if (trackingToggle) {
            toggleHaloPaint.setAlpha(28);
            canvas.drawCircle(iconCx, iconCy, dp(16.5f), toggleHaloPaint);
        }

        int iconAlpha = Math.round(220f + 35f * expandProgress);
        float rotationDeg = expandProgress * 20f + blurStrength * 30f;
        drawApertureIcon(
                canvas,
                iconCx,
                iconCy,
                dp(9.4f),
                Color.argb(iconAlpha, 255, 255, 255),
                rotationDeg
        );

        if (expandProgress > 0.08f) {
            float contentAlpha = clamp01((expandProgress - 0.16f) / 0.84f);
            int alpha255 = Math.round(contentAlpha * 255f);

            float dividerX = left + dp(45);
            dividerPaint.setAlpha(Math.round(contentAlpha * 46f));
            canvas.drawLine(dividerX, h * 0.5f - dp(9.5f), dividerX, h * 0.5f + dp(9.5f), dividerPaint);

            float fStop = 4.0f * (float) Math.pow(1.4f / 4.0f, blurStrength);
            String label = String.format(Locale.US, "f/%.1f", fStop);
            float labelCx = left + dp(70);
            Paint.FontMetrics fm = textPaint.getFontMetrics();
            float textBaseline = h * 0.5f - (fm.ascent + fm.descent) * 0.5f;
            textPaint.setAlpha(alpha255);
            canvas.drawText(label, labelCx, textBaseline, textPaint);

            float sliderLeft = left + dp(98);
            float sliderRight = right - dp(18);
            if (sliderRight > sliderLeft + dp(12)) {
                float cy = h * 0.5f;
                float span = sliderRight - sliderLeft;
                float thumbX = sliderLeft + span * blurStrength;

                for (int i = 0; i < TICK_COUNT; i++) {
                    float fraction = i / (float) (TICK_COUNT - 1);
                    float tx = sliderLeft + span * fraction;
                    boolean major = (i % 4 == 0);
                    float halfH = dp(major ? 5.2f : 3.2f);
                    boolean activeTick = fraction <= blurStrength + 0.015f;
                    tickPaint.setStrokeWidth(dp(major ? 1.35f : 1.0f));
                    int tickAlpha = activeTick
                            ? Math.round(contentAlpha * (major ? 195f : 135f))
                            : Math.round(contentAlpha * (major ? 90f : 52f));
                    tickPaint.setAlpha(tickAlpha);
                    canvas.drawLine(tx, cy - halfH, tx, cy + halfH, tickPaint);
                }

                trackBgPaint.setAlpha(Math.round(contentAlpha * 68f));
                canvas.drawLine(sliderLeft, cy, sliderRight, cy, trackBgPaint);

                trackFillPaint.setAlpha(alpha255);
                canvas.drawLine(sliderLeft, cy, thumbX, cy, trackFillPaint);

                float thumbRadius = dp(7.0f + 1.8f * dragProgress);
                if (dragProgress > 0.01f) {
                    thumbHaloPaint.setAlpha(Math.round(contentAlpha * 62f * dragProgress));
                    canvas.drawCircle(thumbX, cy, thumbRadius + dp(4.2f * dragProgress), thumbHaloPaint);
                }

                thumbShadowPaint.setAlpha(Math.round(contentAlpha * 105f));
                canvas.drawCircle(thumbX, cy + dp(1.2f), thumbRadius + dp(0.8f), thumbShadowPaint);

                thumbPaint.setAlpha(alpha255);
                canvas.drawCircle(thumbX, cy, thumbRadius, thumbPaint);

                thumbInnerDotPaint.setAlpha(Math.round(contentAlpha * 42f));
                canvas.drawCircle(thumbX, cy, dp(2.0f), thumbInnerDotPaint);
            }
        }
    }

    private void drawApertureIcon(
            Canvas canvas,
            float cx,
            float cy,
            float r,
            int color,
            float rotationDeg
    ) {
        iconPaint.setColor(color);
        iconPaint.setStrokeWidth(dp(1.65f));
        canvas.drawCircle(cx, cy, r, iconPaint);

        float innerR = r * 0.36f;
        iconPaint.setStrokeWidth(dp(1.30f));
        for (int i = 0; i < 6; i++) {
            double angle = Math.toRadians(i * 60.0 - 15.0 + rotationDeg);
            double bladeAngle = angle + Math.toRadians(52.0);
            float x1 = cx + (float) (Math.cos(angle) * innerR);
            float y1 = cy + (float) (Math.sin(angle) * innerR);
            float x2 = cx + (float) (Math.cos(bladeAngle) * (r * 0.93f));
            float y2 = cy + (float) (Math.sin(bladeAngle) * (r * 0.93f));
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
                    animateDrag(true);
                    lastHapticStep = Math.round(blurStrength * 6f);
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
                    animateDrag(false);
                }
                trackingToggle = false;
                draggingSlider = false;
                invalidate();
                return true;

            case MotionEvent.ACTION_CANCEL:
                if (draggingSlider) {
                    animateDrag(false);
                }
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
        float sliderLeft = pillLeft + dp(98);
        float sliderRight = pillRight - dp(18);
        if (sliderRight <= sliderLeft) return;
        float newStrength = clamp01((x - sliderLeft) / (sliderRight - sliderLeft));
        if (Math.abs(newStrength - blurStrength) < 0.002f) return;
        blurStrength = newStrength;

        int step = Math.round(blurStrength * 6f);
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
        expandAnimator.setDuration(240L);
        expandAnimator.setInterpolator(expand
                ? new OvershootInterpolator(0.55f)
                : new DecelerateInterpolator());
        expandAnimator.addUpdateListener(animation -> {
            expandProgress = clamp01((float) animation.getAnimatedValue());
            invalidate();
        });
        expandAnimator.start();
    }

    private void animateDrag(boolean active) {
        if (dragAnimator != null) {
            dragAnimator.cancel();
            dragAnimator = null;
        }
        dragAnimator = ValueAnimator.ofFloat(dragProgress, active ? 1f : 0f);
        dragAnimator.setDuration(140L);
        dragAnimator.setInterpolator(new DecelerateInterpolator());
        dragAnimator.addUpdateListener(animation -> {
            dragProgress = (float) animation.getAnimatedValue();
            invalidate();
        });
        dragAnimator.start();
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
