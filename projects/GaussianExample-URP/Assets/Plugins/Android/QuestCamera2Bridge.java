package com.glimpse.camera;

import android.Manifest;
import android.app.Activity;
import android.content.Context;
import android.content.pm.PackageManager;
import android.graphics.ImageFormat;
import android.graphics.Rect;
import android.hardware.camera2.CameraAccessException;
import android.hardware.camera2.CameraCaptureSession;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraDevice;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.CaptureRequest;
import android.hardware.camera2.params.StreamConfigurationMap;
import android.media.Image;
import android.media.ImageReader;
import android.os.Build;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.SystemClock;
import android.util.Log;
import android.util.Size;
import android.view.Surface;

import java.nio.ByteBuffer;
import java.util.Collections;
import java.util.List;

/**
 * Non-blocking Android Camera2 bridge for Meta Quest 3 Passthrough Camera API.
 * All Camera2 open/close/configure operations execute exclusively on a dedicated
 * HandlerThread so Unity's main thread never blocks or deadlocks (preventing ANRs).
 */
public final class QuestCamera2Bridge {
    private static final String TAG = "QuestCamera2Bridge";
    private static final String PERMISSION_HEADSET_CAMERA = "horizonos.permission.HEADSET_CAMERA";
    private static final String KEY_CAMERA_SOURCE = "com.meta.extra_metadata.camera_source";
    private static final String KEY_CAMERA_POSITION = "com.meta.extra_metadata.position";
    private static final long MIN_COPY_INTERVAL_MS = 140L;

    private final Object threadInitLock = new Object();
    private final Object frameLock = new Object();

    private HandlerThread backgroundThread;
    private Handler backgroundHandler;

    // Accessed only on backgroundHandler:
    private CameraManager cameraManager;
    private CameraDevice cameraDevice;
    private CameraCaptureSession captureSession;
    private ImageReader imageReader;
    private byte[] backBuffer;
    private long lastCopyUptimeMs;

    // Shared immutable/volatile state read lock-free from Unity main thread:
    private volatile boolean desiredActive;
    private volatile int lifecycleGeneration;
    private volatile boolean isRunning;
    private volatile String status = "Idle";
    private volatile int requestedWidth = 800;
    private volatile int requestedHeight = 600;
    private volatile int frameWidth;
    private volatile int frameHeight;
    private volatile long frameSequence;

    private byte[] frontBuffer;

    private volatile float[] intrinsicsSnapshot;
    private volatile float[] extrinsicsSnapshot = new float[8];

    public void startCamera(Activity activity, int reqWidth, int reqHeight) {
        if (activity == null) {
            status = "No Android activity";
            return;
        }

        final Context appContext = activity.getApplicationContext();
        final int clampedW = Math.max(320, Math.min(1280, reqWidth));
        final int clampedH = Math.max(240, Math.min(960, reqHeight));

        requestedWidth = clampedW;
        requestedHeight = clampedH;

        if (!hasCameraPermission(activity)) {
            desiredActive = false;
            lifecycleGeneration++;
            status = "Waiting for headset camera permission";
            return;
        }

        desiredActive = true;
        final int gen = ++lifecycleGeneration;
        status = "Starting camera…";

        Handler h = ensureBackgroundHandler();
        h.post(() -> startCameraOnBgThread(appContext, clampedW, clampedH, gen));
    }

    public void pauseCamera() {
        desiredActive = false;
        final int gen = ++lifecycleGeneration;
        isRunning = false;
        status = "Camera paused";

        Handler h = getBackgroundHandlerIfStarted();
        if (h != null) {
            h.post(() -> {
                if (lifecycleGeneration == gen || !desiredActive) {
                    closeInternalOnBgThread();
                }
            });
        }
    }

    public void resumeCamera(Activity activity) {
        startCamera(activity, requestedWidth, requestedHeight);
    }

    public void stopCamera() {
        desiredActive = false;
        lifecycleGeneration++;
        isRunning = false;
        status = "Camera stopped";

        Handler h = getBackgroundHandlerIfStarted();
        if (h != null) {
            h.post(() -> {
                closeInternalOnBgThread();
                stopBackgroundThreadOnBgThread();
            });
        }
    }

    public boolean isRunning() {
        return isRunning;
    }

    public String getStatus() {
        return status;
    }

    public int getFrameWidth() {
        return frameWidth;
    }

    public int getFrameHeight() {
        return frameHeight;
    }

    public long getFrameSequence() {
        return frameSequence;
    }

    public byte[] copyLatestGrayscaleFrame() {
        synchronized (frameLock) {
            if (frontBuffer == null || frameSequence == 0L) {
                return null;
            }
            byte[] copy = new byte[frontBuffer.length];
            System.arraycopy(frontBuffer, 0, copy, 0, frontBuffer.length);
            return copy;
        }
    }

    public float[] getIntrinsics() {
        return intrinsicsSnapshot;
    }

    public float[] getExtrinsics() {
        return extrinsicsSnapshot;
    }

    private Handler ensureBackgroundHandler() {
        synchronized (threadInitLock) {
            if (backgroundThread == null) {
                backgroundThread = new HandlerThread("QuestCamera2Bridge");
                backgroundThread.start();
                backgroundHandler = new Handler(backgroundThread.getLooper());
            }
            return backgroundHandler;
        }
    }

    private Handler getBackgroundHandlerIfStarted() {
        synchronized (threadInitLock) {
            return backgroundHandler;
        }
    }

    private void stopBackgroundThreadOnBgThread() {
        synchronized (threadInitLock) {
            if (backgroundThread != null) {
                backgroundThread.quitSafely();
                backgroundThread = null;
                backgroundHandler = null;
            }
        }
    }

    private void startCameraOnBgThread(Context appContext, int reqW, int reqH, int gen) {
        if (!desiredActive || gen != lifecycleGeneration) {
            return;
        }

        if (cameraDevice != null && isRunning && frameWidth > 0 && frameHeight > 0) {
            return;
        }

        closeInternalOnBgThread();

        cameraManager = (CameraManager) appContext.getSystemService(Context.CAMERA_SERVICE);
        if (cameraManager == null) {
            status = "CameraManager unavailable";
            return;
        }

        try {
            String chosenId = selectBestCameraId(cameraManager);
            if (chosenId == null) {
                status = "No camera device found";
                return;
            }

            CameraCharacteristics chars = cameraManager.getCameraCharacteristics(chosenId);
            Size chosenSize = chooseOutputSize(chars, reqW, reqH);
            int w = chosenSize.getWidth();
            int h = chosenSize.getHeight();

            synchronized (frameLock) {
                frameWidth = w;
                frameHeight = h;
                frontBuffer = new byte[w * h];
                frameSequence = 0L;
            }
            backBuffer = new byte[w * h];
            lastCopyUptimeMs = 0L;

            extractIntrinsics(chars, w, h);
            extractExtrinsics(chars);

            imageReader = ImageReader.newInstance(w, h, ImageFormat.YUV_420_888, 2);
            imageReader.setOnImageAvailableListener(this::onImageAvailable, backgroundHandler);

            status = "Opening cam " + chosenId + " (" + w + "x" + h + ")";
            cameraManager.openCamera(chosenId, new CameraDevice.StateCallback() {
                @Override
                public void onOpened(CameraDevice camera) {
                    if (!desiredActive || gen != lifecycleGeneration) {
                        camera.close();
                        return;
                    }
                    cameraDevice = camera;
                    createCaptureSessionOnBgThread(chars, w, h, gen);
                }

                @Override
                public void onDisconnected(CameraDevice camera) {
                    isRunning = false;
                    status = "Camera disconnected";
                    camera.close();
                    if (cameraDevice == camera) {
                        cameraDevice = null;
                    }
                }

                @Override
                public void onError(CameraDevice camera, int error) {
                    isRunning = false;
                    status = "Camera error " + error;
                    camera.close();
                    if (cameraDevice == camera) {
                        cameraDevice = null;
                    }
                }
            }, backgroundHandler);
        } catch (SecurityException se) {
            isRunning = false;
            status = "Camera permission denied";
            Log.w(TAG, "SecurityException opening camera", se);
        } catch (Exception e) {
            isRunning = false;
            status = "Camera start failed: " + e.getMessage();
            Log.w(TAG, "Exception starting camera", e);
        }
    }

    private void createCaptureSessionOnBgThread(CameraCharacteristics chars, int w, int h, int gen) {
        if (cameraDevice == null || imageReader == null || !desiredActive || gen != lifecycleGeneration) {
            closeInternalOnBgThread();
            return;
        }
        try {
            Surface surface = imageReader.getSurface();
            CaptureRequest.Builder builder = cameraDevice.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW);
            builder.addTarget(surface);

            int[] afModes = chars.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES);
            if (afModes != null) {
                for (int mode : afModes) {
                    if (mode == CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE) {
                        builder.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE);
                        break;
                    }
                }
            }
            builder.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON);

            cameraDevice.createCaptureSession(
                Collections.singletonList(surface),
                new CameraCaptureSession.StateCallback() {
                    @Override
                    public void onConfigured(CameraCaptureSession session) {
                        if (cameraDevice == null || !desiredActive || gen != lifecycleGeneration) {
                            session.close();
                            return;
                        }
                        captureSession = session;
                        try {
                            captureSession.setRepeatingRequest(builder.build(), null, backgroundHandler);
                            isRunning = true;
                            status = "Live " + w + "x" + h;
                        } catch (Exception e) {
                            isRunning = false;
                            status = "Capture start failed: " + e.getMessage();
                        }
                    }

                    @Override
                    public void onConfigureFailed(CameraCaptureSession session) {
                        isRunning = false;
                        status = "Camera session config failed";
                    }
                },
                backgroundHandler
            );
        } catch (Exception e) {
            isRunning = false;
            status = "Session create failed: " + e.getMessage();
        }
    }

    private void onImageAvailable(ImageReader reader) {
        Image image = null;
        try {
            image = reader.acquireLatestImage();
            if (image == null || !desiredActive) {
                return;
            }

            long nowMs = SystemClock.uptimeMillis();
            if (frameSequence > 0L && (nowMs - lastCopyUptimeMs) < MIN_COPY_INTERVAL_MS) {
                return;
            }

            Image.Plane[] planes = image.getPlanes();
            if (planes == null || planes.length == 0) {
                return;
            }

            int w = image.getWidth();
            int h = image.getHeight();
            if (w != frameWidth || h != frameHeight || backBuffer == null || backBuffer.length != w * h) {
                return;
            }

            Image.Plane yPlane = planes[0];
            ByteBuffer buf = yPlane.getBuffer();
            int rowStride = yPlane.getRowStride();
            int pixelStride = yPlane.getPixelStride();

            if (pixelStride == 1 && rowStride == w) {
                buf.rewind();
                buf.get(backBuffer, 0, w * h);
            } else if (pixelStride == 1) {
                for (int y = 0; y < h; y++) {
                    buf.position(y * rowStride);
                    buf.get(backBuffer, y * w, w);
                }
            } else {
                for (int y = 0; y < h; y++) {
                    int rowBase = y * rowStride;
                    int dstBase = y * w;
                    for (int x = 0; x < w; x++) {
                        backBuffer[dstBase + x] = buf.get(rowBase + x * pixelStride);
                    }
                }
            }

            lastCopyUptimeMs = nowMs;
            long seq;
            synchronized (frameLock) {
                byte[] tmp = frontBuffer;
                frontBuffer = backBuffer;
                backBuffer = tmp;
                seq = frameSequence + 1L;
                frameSequence = seq;
            }
            if (seq == 1L) {
                Log.i(TAG, "First Camera2 frame received: " + w + "x" + h);
            }
        } catch (Exception e) {
            Log.w(TAG, "Frame read exception", e);
        } finally {
            if (image != null) {
                image.close();
            }
        }
    }

    private void closeInternalOnBgThread() {
        isRunning = false;
        if (captureSession != null) {
            try {
                captureSession.close();
            } catch (Exception ignored) {
            }
            captureSession = null;
        }
        if (cameraDevice != null) {
            try {
                cameraDevice.close();
            } catch (Exception ignored) {
            }
            cameraDevice = null;
        }
        if (imageReader != null) {
            try {
                imageReader.close();
            } catch (Exception ignored) {
            }
            imageReader = null;
        }
    }

    private static boolean hasCameraPermission(Context context) {
        boolean hasHeadset = context.checkSelfPermission(PERMISSION_HEADSET_CAMERA) == PackageManager.PERMISSION_GRANTED;
        boolean hasCamera = context.checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED;
        String mfr = Build.MANUFACTURER != null ? Build.MANUFACTURER : "";
        boolean isMetaDevice = mfr.equalsIgnoreCase("Oculus") || mfr.equalsIgnoreCase("Meta");
        Log.i(TAG, "Permissions check: HEADSET_CAMERA=" + hasHeadset + ", CAMERA=" + hasCamera + ", manufacturer=" + mfr);
        return isMetaDevice ? hasHeadset : (hasHeadset || hasCamera);
    }

    private String selectBestCameraId(CameraManager manager) throws CameraAccessException {
        String[] ids = manager.getCameraIdList();
        if (ids == null || ids.length == 0) {
            return null;
        }

        String pos0Passthrough = null;
        String anyPassthrough = null;
        String anyBack = null;

        for (String id : ids) {
            CameraCharacteristics chars = manager.getCameraCharacteristics(id);
            Integer source = readVendorInt(chars, KEY_CAMERA_SOURCE);
            Integer position = readVendorInt(chars, KEY_CAMERA_POSITION);
            Integer facing = chars.get(CameraCharacteristics.LENS_FACING);
            Log.i(TAG, "Camera id=" + id + " source=" + source + " position=" + position + " facing=" + facing);

            if (source != null && source == 0) {
                if (position != null && position == 0 && pos0Passthrough == null) {
                    pos0Passthrough = id;
                }
                if (anyPassthrough == null) {
                    anyPassthrough = id;
                }
            }

            if (anyBack == null && facing != null && facing == CameraCharacteristics.LENS_FACING_BACK) {
                anyBack = id;
            }
        }

        String chosen = pos0Passthrough != null ? pos0Passthrough : (anyPassthrough != null ? anyPassthrough : (anyBack != null ? anyBack : ids[0]));
        Log.i(TAG, "Selected camera id=" + chosen);
        return chosen;
    }

    private static Integer readVendorInt(CameraCharacteristics chars, String keyName) {
        List<CameraCharacteristics.Key<?>> keys = chars.getKeys();
        if (keys == null) {
            return null;
        }
        for (CameraCharacteristics.Key<?> key : keys) {
            if (keyName.equals(key.getName())) {
                Object val = chars.get(key);
                if (val instanceof Integer) {
                    return (Integer) val;
                }
                if (val instanceof int[] && ((int[]) val).length > 0) {
                    return ((int[]) val)[0];
                }
                if (val instanceof Byte) {
                    return ((Byte) val).intValue();
                }
                if (val instanceof byte[] && ((byte[]) val).length > 0) {
                    return ((byte[]) val)[0] & 0xFF;
                }
            }
        }
        return null;
    }

    private static Size chooseOutputSize(CameraCharacteristics chars, int reqW, int reqH) {
        StreamConfigurationMap map = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);
        if (map == null) {
            return new Size(reqW, reqH);
        }

        Size[] sizes = map.getOutputSizes(ImageFormat.YUV_420_888);
        if (sizes == null || sizes.length == 0) {
            return new Size(reqW, reqH);
        }

        Size best = sizes[0];
        double bestScore = Double.MAX_VALUE;
        double targetAspect = (double) reqW / Math.max(1, reqH);

        for (Size s : sizes) {
            int w = s.getWidth();
            int h = s.getHeight();
            if (w < 320 || h < 240 || w > 1280) {
                continue;
            }
            double aspectDiff = Math.abs(((double) w / h) - targetAspect);
            double sizeDiff = Math.abs(w - reqW) / (double) reqW + Math.abs(h - reqH) / (double) reqH;
            double score = sizeDiff + aspectDiff * 2.0;
            if (score < bestScore) {
                bestScore = score;
                best = s;
            }
        }
        return best;
    }

    private void extractIntrinsics(CameraCharacteristics chars, int outW, int outH) {
        float[] cal = chars.get(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION);
        Rect active = chars.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE);
        if (cal == null || cal.length < 4 || active == null || active.width() <= 0 || active.height() <= 0) {
            intrinsicsSnapshot = null;
            return;
        }

        float aw = active.width();
        float ah = active.height();
        float targetAspect = (float) outW / Math.max(1, outH);
        float activeAspect = aw / ah;

        float cropW = aw;
        float cropH = ah;
        float cropOffX = 0f;
        float cropOffY = 0f;

        if (activeAspect > targetAspect) {
            cropW = ah * targetAspect;
            cropOffX = (aw - cropW) * 0.5f;
        } else if (activeAspect < targetAspect) {
            cropH = aw / targetAspect;
            cropOffY = (ah - cropH) * 0.5f;
        }

        float scaleX = outW / cropW;
        float scaleY = outH / cropH;

        float fx = cal[0] * scaleX;
        float fy = cal[1] * scaleY;
        float cx = (cal[2] - cropOffX) * scaleX;
        float cy = (cal[3] - cropOffY) * scaleY;

        intrinsicsSnapshot = (fx > 1f && fy > 1f) ? new float[]{fx, fy, cx, cy} : null;
    }

    private void extractExtrinsics(CameraCharacteristics chars) {
        float[] t = chars.get(CameraCharacteristics.LENS_POSE_TRANSLATION);
        float[] r = chars.get(CameraCharacteristics.LENS_POSE_ROTATION);
        if (t != null && t.length >= 3 && r != null && r.length >= 4) {
            extrinsicsSnapshot = new float[]{t[0], t[1], t[2], r[0], r[1], r[2], r[3], 1.0f};
        } else {
            extrinsicsSnapshot = new float[8];
        }
    }
}
