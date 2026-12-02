package org.telegram.utils.recorder.round;

import android.graphics.Bitmap;
import android.opengl.GLES20;
import android.os.SystemClock;

import androidx.annotation.NonNull;

import com.google.mlkit.vision.common.InputImage;
import com.google.mlkit.vision.segmentation.Segmentation;
import com.google.mlkit.vision.segmentation.Segmenter;
import com.google.mlkit.vision.segmentation.selfie.SelfieSegmenterOptions;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Real-time iPhone-style portrait background blur for Telegram 13.4+ round videos.
 * Runs ML Kit Selfie Segmentation asynchronously on a 256x256 upright copy,
 * applies true 100% background premultiplied 4-pass halo-free bokeh with optical aperture
 * scaling (f/4.0 - f/1.4), and refines the silhouette via a joint bilateral + edge-trim shader.
 */
final class RoundVideoPortraitBlur {

    private static final int SEG_SIZE = 256;
    private static final long MIN_SEG_INTERVAL_NS = 20_000_000L;

    private static final int TEX_RAW = 0;
    private static final int TEX_SEG_INPUT = 1;
    private static final int TEX_MASK = 2;
    private static final int TEX_BLUR_A = 3;
    private static final int TEX_BLUR_B = 4;
    private static final int TEX_COMPOSITE = 5;

    private static final int FBO_RAW = 0;
    private static final int FBO_SEG_INPUT = 1;
    private static final int FBO_BLUR_A = 2;
    private static final int FBO_BLUR_B = 3;
    private static final int FBO_COMPOSITE = 4;

    private static final String VERTEX_SHADER =
            "attribute vec4 aPosition;\n" +
            "attribute vec4 aTextureCoord;\n" +
            "varying vec2 vTextureCoord;\n" +
            "void main() {\n" +
            "    gl_Position = aPosition;\n" +
            "    vTextureCoord = aTextureCoord.xy;\n" +
            "}\n";

    private static final String FLIP_Y_FRAGMENT_SHADER =
            "precision mediump float;\n" +
            "varying vec2 vTextureCoord;\n" +
            "uniform sampler2D sTexture;\n" +
            "void main() {\n" +
            "    gl_FragColor = texture2D(sTexture, vec2(vTextureCoord.x, 1.0 - vTextureCoord.y));\n" +
            "}\n";

    private static final String MASKED_BLUR_FRAGMENT_SHADER =
            "#ifdef GL_FRAGMENT_PRECISION_HIGH\n" +
            "precision highp float;\n" +
            "#else\n" +
            "precision mediump float;\n" +
            "#endif\n" +
            "varying vec2 vTextureCoord;\n" +
            "uniform sampler2D sTexture;\n" +
            "uniform sampler2D mTexture;\n" +
            "uniform vec2 uTexelOffset;\n" +
            "uniform float uFirstPass;\n" +
            "vec4 sampleTap(vec2 uv, float kernelW) {\n" +
            "    vec2 cUv = clamp(uv, 0.002, 0.998);\n" +
            "    vec4 src = texture2D(sTexture, cUv);\n" +
            "    if (uFirstPass > 0.5) {\n" +
            "        float fg = texture2D(mTexture, vec2(cUv.x, 1.0 - cUv.y)).a;\n" +
            "        float bg = 1.0 - smoothstep(0.06, 0.30, fg);\n" +
            "        float w = kernelW * bg;\n" +
            "        return vec4(src.rgb * w, w);\n" +
            "    }\n" +
            "    return vec4(src.rgb * kernelW, src.a * kernelW);\n" +
            "}\n" +
            "void main() {\n" +
            "    vec2 uv0 = vTextureCoord;\n" +
            "    vec4 acc = sampleTap(uv0, 0.2120);\n" +
            "    vec2 o1 = uTexelOffset * 1.384615;\n" +
            "    acc += sampleTap(uv0 + o1, 0.2956);\n" +
            "    acc += sampleTap(uv0 - o1, 0.2956);\n" +
            "    vec2 o2 = uTexelOffset * 3.230769;\n" +
            "    acc += sampleTap(uv0 + o2, 0.0657);\n" +
            "    acc += sampleTap(uv0 - o2, 0.0657);\n" +
            "    vec2 o3 = uTexelOffset * 5.0;\n" +
            "    acc += sampleTap(uv0 + o3, 0.0327);\n" +
            "    acc += sampleTap(uv0 - o3, 0.0327);\n" +
            "    if (acc.a > 0.001) {\n" +
            "        vec3 color = acc.rgb / acc.a;\n" +
            "        float outA = clamp(acc.a * 1.55, 0.0, 1.0);\n" +
            "        gl_FragColor = vec4(color * outA, outA);\n" +
            "    } else {\n" +
            "        gl_FragColor = vec4(0.0, 0.0, 0.0, 0.0);\n" +
            "    }\n" +
            "}\n";

    private static final String COMPOSITE_FRAGMENT_SHADER =
            "#ifdef GL_FRAGMENT_PRECISION_HIGH\n" +
            "precision highp float;\n" +
            "#else\n" +
            "precision mediump float;\n" +
            "#endif\n" +
            "varying vec2 vTextureCoord;\n" +
            "uniform sampler2D sTexture;\n" +
            "uniform sampler2D bTexture;\n" +
            "uniform sampler2D mTexture;\n" +
            "uniform vec2 uMaskStep;\n" +
            "uniform float uEdgeLow;\n" +
            "uniform float uEdgeHigh;\n" +
            "vec3 sampleBilateral(vec2 uv, vec3 centerRgb, float spatialW) {\n" +
            "    vec2 cUv = clamp(uv, 0.002, 0.998);\n" +
            "    vec3 sampleRgb = texture2D(sTexture, cUv).rgb;\n" +
            "    vec3 d = sampleRgb - centerRgb;\n" +
            "    float w = spatialW * exp(-dot(d, d) * 14.0);\n" +
            "    float m = texture2D(mTexture, vec2(cUv.x, 1.0 - cUv.y)).a;\n" +
            "    return vec3(m * w, w, m);\n" +
            "}\n" +
            "void main() {\n" +
            "    vec2 uv = vTextureCoord;\n" +
            "    vec3 sharp = texture2D(sTexture, uv).rgb;\n" +
            "    vec4 blurSample = texture2D(bTexture, uv);\n" +
            "    vec3 blurred = blurSample.a > 0.01 ? clamp(blurSample.rgb / blurSample.a, 0.0, 1.0) : sharp;\n" +
            "    vec2 dx = vec2(uMaskStep.x, 0.0);\n" +
            "    vec2 dy = vec2(0.0, uMaskStep.y);\n" +
            "    float centerMask = texture2D(mTexture, vec2(uv.x, 1.0 - uv.y)).a;\n" +
            "    vec2 acc = vec2(centerMask * 0.25, 0.25);\n" +
            "    vec3 s1 = sampleBilateral(uv + dx, sharp, 0.125);\n" +
            "    vec3 s2 = sampleBilateral(uv - dx, sharp, 0.125);\n" +
            "    vec3 s3 = sampleBilateral(uv + dy, sharp, 0.125);\n" +
            "    vec3 s4 = sampleBilateral(uv - dy, sharp, 0.125);\n" +
            "    acc += s1.xy + s2.xy + s3.xy + s4.xy;\n" +
            "    acc += sampleBilateral(uv + dx + dy, sharp, 0.0625).xy;\n" +
            "    acc += sampleBilateral(uv + dx - dy, sharp, 0.0625).xy;\n" +
            "    acc += sampleBilateral(uv - dx + dy, sharp, 0.0625).xy;\n" +
            "    acc += sampleBilateral(uv - dx - dy, sharp, 0.0625).xy;\n" +
            "    float refinedMask = acc.x / max(acc.y, 0.0001);\n" +
            "    float minCardinal = min(min(s1.z, s2.z), min(s3.z, s4.z));\n" +
            "    float trimFactor = 0.38 * (1.0 - smoothstep(0.72, 0.94, refinedMask));\n" +
            "    float trimmedMask = mix(refinedMask, min(refinedMask, (refinedMask + minCardinal) * 0.5), trimFactor);\n" +
            "    float fg = smoothstep(uEdgeLow, uEdgeHigh, trimmedMask);\n" +
            "    gl_FragColor = vec4(mix(blurred, sharp, fg), 1.0);\n" +
            "}\n";

    private final int outputSize;
    private final int blurSize;
    private final int[] textures = new int[6];
    private final int[] frameBuffers = new int[5];

    private final int flipProgram;
    private final int flipTexHandle;

    private final int blurProgram;
    private final int blurTexHandle;
    private final int blurMaskHandle;
    private final int blurOffsetHandle;
    private final int blurFirstPassHandle;

    private final int compositeProgram;
    private final int compSharpHandle;
    private final int compBlurHandle;
    private final int compMaskHandle;
    private final int compMaskStepHandle;
    private final int compEdgeLowHandle;
    private final int compEdgeHighHandle;

    private final ByteBuffer readPixelsBuffer;
    private final Bitmap segBitmap;
    private final ExecutorService segExecutor;
    private final AtomicBoolean segInFlight = new AtomicBoolean(false);
    private final Object maskLock = new Object();

    private Segmenter segmenter;
    private float[] rawMaskFloats;
    private float[] smoothedMask;
    private byte[] pendingMaskBytes;
    private ByteBuffer maskUploadBuffer;
    private int pendingMaskWidth;
    private int pendingMaskHeight;
    private int uploadedMaskWidth = SEG_SIZE;
    private int uploadedMaskHeight = SEG_SIZE;
    private boolean maskDirty;
    private boolean hasMaskHistory;
    private boolean hasMaskUploaded;
    private long lastSegSubmitNs;

    private volatile boolean enabled;
    private volatile float strength = 0.55f;
    private volatile boolean released;

    RoundVideoPortraitBlur(int outputSize) {
        this.outputSize = outputSize;
        this.blurSize = Math.max(128, outputSize / 2);

        flipProgram = linkProgram(VERTEX_SHADER, FLIP_Y_FRAGMENT_SHADER);
        flipTexHandle = GLES20.glGetUniformLocation(flipProgram, "sTexture");

        blurProgram = linkProgram(VERTEX_SHADER, MASKED_BLUR_FRAGMENT_SHADER);
        blurTexHandle = GLES20.glGetUniformLocation(blurProgram, "sTexture");
        blurMaskHandle = GLES20.glGetUniformLocation(blurProgram, "mTexture");
        blurOffsetHandle = GLES20.glGetUniformLocation(blurProgram, "uTexelOffset");
        blurFirstPassHandle = GLES20.glGetUniformLocation(blurProgram, "uFirstPass");

        compositeProgram = linkProgram(VERTEX_SHADER, COMPOSITE_FRAGMENT_SHADER);
        compSharpHandle = GLES20.glGetUniformLocation(compositeProgram, "sTexture");
        compBlurHandle = GLES20.glGetUniformLocation(compositeProgram, "bTexture");
        compMaskHandle = GLES20.glGetUniformLocation(compositeProgram, "mTexture");
        compMaskStepHandle = GLES20.glGetUniformLocation(compositeProgram, "uMaskStep");
        compEdgeLowHandle = GLES20.glGetUniformLocation(compositeProgram, "uEdgeLow");
        compEdgeHighHandle = GLES20.glGetUniformLocation(compositeProgram, "uEdgeHigh");

        GLES20.glGenTextures(textures.length, textures, 0);
        createRgbaTexture(TEX_RAW, outputSize, outputSize);
        createRgbaTexture(TEX_SEG_INPUT, SEG_SIZE, SEG_SIZE);
        createAlphaTexture(TEX_MASK, uploadedMaskWidth, uploadedMaskHeight);
        createRgbaTexture(TEX_BLUR_A, blurSize, blurSize);
        createRgbaTexture(TEX_BLUR_B, blurSize, blurSize);
        createRgbaTexture(TEX_COMPOSITE, outputSize, outputSize);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, 0);

        GLES20.glGenFramebuffers(frameBuffers.length, frameBuffers, 0);
        attachFrameBuffer(FBO_RAW, TEX_RAW);
        attachFrameBuffer(FBO_SEG_INPUT, TEX_SEG_INPUT);
        attachFrameBuffer(FBO_BLUR_A, TEX_BLUR_A);
        attachFrameBuffer(FBO_BLUR_B, TEX_BLUR_B);
        attachFrameBuffer(FBO_COMPOSITE, TEX_COMPOSITE);
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0);

        readPixelsBuffer = ByteBuffer.allocateDirect(SEG_SIZE * SEG_SIZE * 4)
                .order(ByteOrder.nativeOrder());
        segBitmap = Bitmap.createBitmap(SEG_SIZE, SEG_SIZE, Bitmap.Config.ARGB_8888);
        segExecutor = Executors.newSingleThreadExecutor(r -> {
            Thread t = new Thread(r, "RoundVideoPortraitSeg");
            t.setPriority(Thread.NORM_PRIORITY + 1);
            return t;
        });

        try {
            SelfieSegmenterOptions options = new SelfieSegmenterOptions.Builder()
                    .setDetectorMode(SelfieSegmenterOptions.STREAM_MODE)
                    .enableRawSizeMask()
                    .build();
            segmenter = Segmentation.getClient(options);
        } catch (Throwable ignore) {
            segmenter = null;
        }
    }

    void setConfig(boolean enabled, float strength) {
        boolean wasEnabled = this.enabled;
        this.enabled = enabled;
        this.strength = Math.max(0f, Math.min(1f, strength));
        if (!wasEnabled && enabled) {
            resetMask();
        }
    }

    boolean isActive() {
        return enabled && segmenter != null && !released;
    }

    void resetMask() {
        synchronized (maskLock) {
            hasMaskHistory = false;
            hasMaskUploaded = false;
            maskDirty = false;
        }
        lastSegSubmitNs = 0L;
    }

    int getRawFrameBufferId() {
        return frameBuffers[FBO_RAW];
    }

    int getOutputTextureId() {
        return hasMaskUploaded ? textures[TEX_COMPOSITE] : textures[TEX_RAW];
    }

    int processCurrentRawFrame(
            @NonNull FloatBuffer vertexBuffer,
            @NonNull FloatBuffer textureBuffer
    ) {
        if (!isActive()) {
            return textures[TEX_RAW];
        }

        maybeSubmitSegmentation(vertexBuffer, textureBuffer);
        uploadPendingMaskIfNeeded();

        if (!hasMaskUploaded) {
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0);
            return textures[TEX_RAW];
        }

        float s = strength;
        float curve = (float) Math.pow(s, 0.70);
        float radius1 = 1.15f + curve * 1.30f;
        float radius2 = 0.85f + curve * 2.40f;
        float texel = 1.0f / blurSize;

        runBlurPass(
                textures[TEX_RAW],
                frameBuffers[FBO_BLUR_A],
                radius1 * texel,
                0f,
                1.0f,
                vertexBuffer,
                textureBuffer
        );

        runBlurPass(
                textures[TEX_BLUR_A],
                frameBuffers[FBO_BLUR_B],
                0f,
                radius1 * texel,
                0.0f,
                vertexBuffer,
                textureBuffer
        );

        runBlurPass(
                textures[TEX_BLUR_B],
                frameBuffers[FBO_BLUR_A],
                radius2 * texel,
                0f,
                0.0f,
                vertexBuffer,
                textureBuffer
        );

        runBlurPass(
                textures[TEX_BLUR_A],
                frameBuffers[FBO_BLUR_B],
                0f,
                radius2 * texel,
                0.0f,
                vertexBuffer,
                textureBuffer
        );

        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, frameBuffers[FBO_COMPOSITE]);
        GLES20.glViewport(0, 0, outputSize, outputSize);
        GLES20.glUseProgram(compositeProgram);
        bindQuadBuffers(vertexBuffer, textureBuffer);

        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, textures[TEX_RAW]);
        GLES20.glUniform1i(compSharpHandle, 0);

        GLES20.glActiveTexture(GLES20.GL_TEXTURE1);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, textures[TEX_BLUR_B]);
        GLES20.glUniform1i(compBlurHandle, 1);

        GLES20.glActiveTexture(GLES20.GL_TEXTURE2);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, textures[TEX_MASK]);
        GLES20.glUniform1i(compMaskHandle, 2);

        float bilateralStep = 2.0f / Math.max(1, outputSize);
        GLES20.glUniform2f(compMaskStepHandle, bilateralStep, bilateralStep);
        float edgeLow = 0.46f + 0.10f * s;
        float edgeHigh = 0.80f + 0.08f * s;
        GLES20.glUniform1f(compEdgeLowHandle, edgeLow);
        GLES20.glUniform1f(compEdgeHighHandle, edgeHigh);
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4);

        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0);
        return textures[TEX_COMPOSITE];
    }

    private void maybeSubmitSegmentation(
            @NonNull FloatBuffer vertexBuffer,
            @NonNull FloatBuffer textureBuffer
    ) {
        Segmenter activeSegmenter = segmenter;
        if (activeSegmenter == null || released) return;
        long nowNs = SystemClock.elapsedRealtimeNanos();
        if (lastSegSubmitNs != 0L && nowNs - lastSegSubmitNs < MIN_SEG_INTERVAL_NS) return;
        if (!segInFlight.compareAndSet(false, true)) return;

        lastSegSubmitNs = nowNs;

        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, frameBuffers[FBO_SEG_INPUT]);
        GLES20.glViewport(0, 0, SEG_SIZE, SEG_SIZE);
        GLES20.glUseProgram(flipProgram);
        bindQuadBuffers(vertexBuffer, textureBuffer);
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, textures[TEX_RAW]);
        GLES20.glUniform1i(flipTexHandle, 0);
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4);

        readPixelsBuffer.position(0);
        GLES20.glReadPixels(
                0,
                0,
                SEG_SIZE,
                SEG_SIZE,
                GLES20.GL_RGBA,
                GLES20.GL_UNSIGNED_BYTE,
                readPixelsBuffer
        );
        readPixelsBuffer.position(0);
        segBitmap.copyPixelsFromBuffer(readPixelsBuffer);

        try {
            InputImage image = InputImage.fromBitmap(segBitmap, 0);
            activeSegmenter.process(image)
                    .addOnSuccessListener(segExecutor, mask -> {
                        try {
                            if (released) return;
                            int w = mask.getWidth();
                            int h = mask.getHeight();
                            int count = w * h;
                            ByteBuffer buf = mask.getBuffer();
                            if (buf == null || count <= 0) return;
                            buf.rewind();
                            if (rawMaskFloats == null || rawMaskFloats.length != count) {
                                rawMaskFloats = new float[count];
                            }
                            FloatBuffer fb = buf.asFloatBuffer();
                            if (fb.remaining() >= count) {
                                fb.get(rawMaskFloats, 0, count);
                            } else {
                                for (int i = 0; i < count; i++) {
                                    rawMaskFloats[i] = buf.getFloat();
                                }
                            }
                            synchronized (maskLock) {
                                if (smoothedMask == null || smoothedMask.length != count) {
                                    smoothedMask = new float[count];
                                    pendingMaskBytes = new byte[count];
                                    hasMaskHistory = false;
                                }
                                if (hasMaskHistory) {
                                    for (int i = 0; i < count; i++) {
                                        float conf = rawMaskFloats[i];
                                        float prev = smoothedMask[i];
                                        float diff = Math.abs(conf - prev);
                                        float value;
                                        if (diff > 0.12f) {
                                            value = conf;
                                        } else {
                                            float alpha = 0.65f + (diff / 0.12f) * 0.35f;
                                            value = prev + alpha * (conf - prev);
                                        }
                                        smoothedMask[i] = value;
                                        int b = (int) (value * 255f + 0.5f);
                                        if (b < 0) b = 0;
                                        else if (b > 255) b = 255;
                                        pendingMaskBytes[i] = (byte) b;
                                    }
                                } else {
                                    for (int i = 0; i < count; i++) {
                                        float value = rawMaskFloats[i];
                                        smoothedMask[i] = value;
                                        int b = (int) (value * 255f + 0.5f);
                                        if (b < 0) b = 0;
                                        else if (b > 255) b = 255;
                                        pendingMaskBytes[i] = (byte) b;
                                    }
                                    hasMaskHistory = true;
                                }
                                pendingMaskWidth = w;
                                pendingMaskHeight = h;
                                maskDirty = true;
                            }
                        } finally {
                            segInFlight.set(false);
                        }
                    })
                    .addOnFailureListener(segExecutor, e -> segInFlight.set(false))
                    .addOnCanceledListener(segExecutor, () -> segInFlight.set(false));
        } catch (Throwable ignore) {
            segInFlight.set(false);
        }
    }

    private void uploadPendingMaskIfNeeded() {
        int w;
        int h;
        synchronized (maskLock) {
            if (!maskDirty || pendingMaskBytes == null) return;
            w = pendingMaskWidth;
            h = pendingMaskHeight;
            int count = w * h;
            if (maskUploadBuffer == null || maskUploadBuffer.capacity() != count) {
                maskUploadBuffer = ByteBuffer.allocateDirect(count);
            }
            maskUploadBuffer.position(0);
            maskUploadBuffer.put(pendingMaskBytes, 0, count);
            maskUploadBuffer.position(0);
            maskDirty = false;
        }

        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, textures[TEX_MASK]);
        GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, 1);
        if (w != uploadedMaskWidth || h != uploadedMaskHeight) {
            uploadedMaskWidth = w;
            uploadedMaskHeight = h;
            GLES20.glTexImage2D(
                    GLES20.GL_TEXTURE_2D,
                    0,
                    GLES20.GL_ALPHA,
                    w,
                    h,
                    0,
                    GLES20.GL_ALPHA,
                    GLES20.GL_UNSIGNED_BYTE,
                    maskUploadBuffer
            );
        } else {
            GLES20.glTexSubImage2D(
                    GLES20.GL_TEXTURE_2D,
                    0,
                    0,
                    0,
                    w,
                    h,
                    GLES20.GL_ALPHA,
                    GLES20.GL_UNSIGNED_BYTE,
                    maskUploadBuffer
            );
        }
        GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, 4);
        hasMaskUploaded = true;
    }

    private void runBlurPass(
            int sourceTexId,
            int targetFboId,
            float offsetX,
            float offsetY,
            float firstPass,
            @NonNull FloatBuffer vertexBuffer,
            @NonNull FloatBuffer textureBuffer
    ) {
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, targetFboId);
        GLES20.glViewport(0, 0, blurSize, blurSize);
        GLES20.glUseProgram(blurProgram);
        bindQuadBuffers(vertexBuffer, textureBuffer);

        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, sourceTexId);
        GLES20.glUniform1i(blurTexHandle, 0);

        GLES20.glActiveTexture(GLES20.GL_TEXTURE1);
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, textures[TEX_MASK]);
        GLES20.glUniform1i(blurMaskHandle, 1);

        GLES20.glUniform2f(blurOffsetHandle, offsetX, offsetY);
        GLES20.glUniform1f(blurFirstPassHandle, firstPass);
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4);
    }

    private static void bindQuadBuffers(
            @NonNull FloatBuffer vertexBuffer,
            @NonNull FloatBuffer textureBuffer
    ) {
        vertexBuffer.position(0);
        GLES20.glVertexAttribPointer(0, 3, GLES20.GL_FLOAT, false, 12, vertexBuffer);
        textureBuffer.position(0);
        GLES20.glVertexAttribPointer(1, 2, GLES20.GL_FLOAT, false, 8, textureBuffer);
    }

    void release() {
        released = true;
        segExecutor.shutdown();
        Segmenter activeSegmenter = segmenter;
        segmenter = null;
        if (activeSegmenter != null) {
            try {
                activeSegmenter.close();
            } catch (Throwable ignore) {
            }
        }
        if (!segBitmap.isRecycled()) {
            segBitmap.recycle();
        }
        GLES20.glDeleteProgram(flipProgram);
        GLES20.glDeleteProgram(blurProgram);
        GLES20.glDeleteProgram(compositeProgram);
        GLES20.glDeleteTextures(textures.length, textures, 0);
        GLES20.glDeleteFramebuffers(frameBuffers.length, frameBuffers, 0);
    }

    private void createRgbaTexture(int index, int width, int height) {
        configureTexture(index);
        GLES20.glTexImage2D(
                GLES20.GL_TEXTURE_2D,
                0,
                GLES20.GL_RGBA,
                width,
                height,
                0,
                GLES20.GL_RGBA,
                GLES20.GL_UNSIGNED_BYTE,
                null
        );
    }

    private void createAlphaTexture(int index, int width, int height) {
        configureTexture(index);
        GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, 1);
        GLES20.glTexImage2D(
                GLES20.GL_TEXTURE_2D,
                0,
                GLES20.GL_ALPHA,
                width,
                height,
                0,
                GLES20.GL_ALPHA,
                GLES20.GL_UNSIGNED_BYTE,
                null
        );
        GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, 4);
    }

    private void configureTexture(int index) {
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, textures[index]);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);
    }

    private void attachFrameBuffer(int fboIndex, int texIndex) {
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, frameBuffers[fboIndex]);
        GLES20.glFramebufferTexture2D(
                GLES20.GL_FRAMEBUFFER,
                GLES20.GL_COLOR_ATTACHMENT0,
                GLES20.GL_TEXTURE_2D,
                textures[texIndex],
                0
        );
        int status = GLES20.glCheckFramebufferStatus(GLES20.GL_FRAMEBUFFER);
        if (status != GLES20.GL_FRAMEBUFFER_COMPLETE) {
            throw new IllegalStateException("Incomplete portrait blur FBO: 0x"
                    + Integer.toHexString(status));
        }
    }

    private static int compileShader(int type, @NonNull String source) {
        int shader = GLES20.glCreateShader(type);
        GLES20.glShaderSource(shader, source);
        GLES20.glCompileShader(shader);
        int[] status = new int[1];
        GLES20.glGetShaderiv(shader, GLES20.GL_COMPILE_STATUS, status, 0);
        if (status[0] == 0) {
            String log = GLES20.glGetShaderInfoLog(shader);
            GLES20.glDeleteShader(shader);
            throw new IllegalStateException("Portrait blur shader error: " + log);
        }
        return shader;
    }

    private static int linkProgram(@NonNull String vertexSource, @NonNull String fragmentSource) {
        int vs = compileShader(GLES20.GL_VERTEX_SHADER, vertexSource);
        int fs = compileShader(GLES20.GL_FRAGMENT_SHADER, fragmentSource);
        int program = GLES20.glCreateProgram();
        GLES20.glAttachShader(program, vs);
        GLES20.glAttachShader(program, fs);
        GLES20.glBindAttribLocation(program, 0, "aPosition");
        GLES20.glBindAttribLocation(program, 1, "aTextureCoord");
        GLES20.glLinkProgram(program);
        GLES20.glDeleteShader(vs);
        GLES20.glDeleteShader(fs);
        int[] status = new int[1];
        GLES20.glGetProgramiv(program, GLES20.GL_LINK_STATUS, status, 0);
        if (status[0] == 0) {
            String log = GLES20.glGetProgramInfoLog(program);
            GLES20.glDeleteProgram(program);
            throw new IllegalStateException("Portrait blur program link error: " + log);
        }
        return program;
    }
}
