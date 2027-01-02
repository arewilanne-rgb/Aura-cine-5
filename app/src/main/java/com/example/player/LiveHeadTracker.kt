package com.example.player

import android.Manifest
import android.annotation.SuppressLint
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.ImageFormat
import android.graphics.Point
import android.graphics.Rect
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.hardware.display.DisplayManager
import android.media.FaceDetector
import android.media.Image
import android.media.ImageReader
import android.os.Handler
import android.os.HandlerThread
import android.view.Display
import android.view.Surface
import androidx.core.content.ContextCompat
import com.example.data.LiveHeadPose
import kotlin.math.PI
import kotlin.math.abs

/**
 * Low-power (~15 Hz ISP + 50 Hz gyroscope feed-forward) predictive live head tracker for dynamic XTC sweet-spot steering.
 *
 * Strictly opt-in and lifecycle-bound: closes Camera2 and Gyroscope immediately when stopped, paused,
 * backgrounded, on headphones, or while one-shot calibration is running.
 * No frames are ever stored or transmitted.
 */
class LiveHeadTracker {

    /**
     * Pure testable adaptive 1-Euro kinematic predictor + gyroscope yaw feed-forward
     * + micro-jitter deadzone + 60 s dark-scene pose hold.
     */
    class HeadPoseSmoother(
        private var fallbackDistMeters: Float = 0.55f,
    ) {
        private var smoothedX: Float = 0f
        private var smoothedDist: Float = fallbackDistMeters
        private var lastRawX: Float = 0f
        private var velX: Float = 0f
        private var velDist: Float = 0f
        private var gyroLeadX: Float = 0f
        private var publishedX: Float = 0f
        private var publishedDist: Float = fallbackDistMeters
        private var hasSeenFace: Boolean = false
        private var lastFaceSeenMs: Long = 0L
        @Volatile
        private var audioLatencySec: Float = 0.0625f

        private fun oneEuroAlpha(dtSec: Float, cutoffHz: Float): Float {
            val tau = 1f / (2f * PI.toFloat() * cutoffHz.coerceAtLeast(0.1f))
            return (dtSec / (dtSec + tau)).coerceIn(0.08f, 0.92f)
        }

        fun updateFallbackDist(distMeters: Float) {
            fallbackDistMeters = distMeters.coerceIn(0.30f, 1.10f)
            if (!hasSeenFace) {
                smoothedDist = fallbackDistMeters
                publishedDist = fallbackDistMeters
            }
        }

        fun updateAudioLatencyMs(latencyMs: Float) {
            if (!latencyMs.isFinite()) return
            audioLatencySec = (latencyMs / 1000f).coerceIn(0.045f, 0.135f)
        }

        fun onFaceDetected(rawXMeters: Float, rawDistMeters: Float, nowMs: Long): LiveHeadPose {
            val clampedX = rawXMeters.coerceIn(-0.20f, 0.20f)
            val clampedD = rawDistMeters.coerceIn(0.30f, 1.10f)

            if (!hasSeenFace) {
                smoothedX = clampedX
                smoothedDist = clampedD
                lastRawX = clampedX
                velX = 0f
                velDist = 0f
                gyroLeadX = 0f
                publishedX = clampedX
                publishedDist = clampedD
                hasSeenFace = true
            } else {
                val dtSec = ((nowMs - lastFaceSeenMs).coerceIn(16L, 500L)) / 1000f
                // Camera frame supersedes transient gyro lead smoothly
                gyroLeadX *= 0.30f
                val prevX = smoothedX
                val prevD = smoothedDist
                val prevVelX = velX
                val rawVx = ((clampedX - prevX) / dtSec).coerceIn(-1.2f, 1.2f)
                val instRawVx = ((clampedX - lastRawX) / dtSec).coerceIn(-1.2f, 1.2f)
                val rawVd = ((clampedD - prevD) / dtSec).coerceIn(-1.2f, 1.2f)
                lastRawX = clampedX
                val velAlpha = oneEuroAlpha(dtSec, 2.5f)
                velX += velAlpha * (rawVx - velX)
                velDist += velAlpha * (rawVd - velDist)

                // Adaptive 1-Euro cutoff: ultra-quiet when still, fast lock when moving
                val speedX = abs(velX)
                val speedD = abs(velDist)
                val fcX = 0.85f + 7.5f * speedX
                val fcD = 0.70f + 5.0f * speedD
                val alphaX = oneEuroAlpha(dtSec, fcX)
                val alphaD = oneEuroAlpha(dtSec, fcD)
                smoothedX += alphaX * (clampedX - smoothedX)
                smoothedDist += alphaD * (clampedD - smoothedDist)

                // Audio-pipeline-latency-aware predictive lookahead (0.72 * audioLatencySec in [35..95 ms])
                // with stop/reversal anti-overshoot guard
                var predSec = (audioLatencySec * 0.72f).coerceIn(0.035f, 0.095f)
                val isStopOrReverse = (instRawVx * prevVelX <= 0f) ||
                    (abs(instRawVx) < 0.35f * abs(prevVelX)) ||
                    (rawVx * prevVelX <= 0f)
                if (isStopOrReverse) {
                    predSec *= 0.25f
                }
                val predLeadX = if (speedX > 0.04f) {
                    (velX * predSec).coerceIn(-0.035f, 0.035f)
                } else {
                    0f
                }
                val candidateX = (smoothedX + predLeadX).coerceIn(-0.20f, 0.20f)
                val candidateD = smoothedDist.coerceIn(0.30f, 1.10f)

                // Micro-jitter deadzone when resting: +/- 1.5 cm lateral, +/- 2.5 cm distance
                val deadX = if (speedX > 0.08f) 0.004f else 0.015f
                val deadD = if (speedD > 0.08f) 0.008f else 0.025f
                if (abs(candidateX - publishedX) >= deadX) {
                    publishedX = candidateX
                }
                if (abs(candidateD - publishedDist) >= deadD) {
                    publishedDist = candidateD
                }
            }
            lastFaceSeenMs = nowMs
            return LiveHeadPose(
                active = true,
                faceDetected = true,
                xMeters = publishedX,
                distMeters = publishedDist,
                updatedAtMs = nowMs,
            )
        }

        /**
         * Zero-latency gyroscope feed-forward when the handheld tablet rotates around the vertical axis.
         * Positive yaw rate (tablet turned left) shifts the listener's relative position to the right, and vice versa.
         * Returns an updated pose only if the shift exceeds 5 mm; null otherwise.
         */
        fun onGyroYawRate(yawRadPerSec: Float, dtSec: Float, nowMs: Long): LiveHeadPose? {
            if (!hasSeenFace) return null
            if (dtSec <= 0f || dtSec > 0.15f) return null
            // Ignore stationary MEMS noise floor (< ~2.3 deg/s)
            if (abs(yawRadPerSec) < 0.04f) return null
            // Keep gyro feed-forward active only while camera face is fresh (< 2 s)
            if ((nowMs - lastFaceSeenMs) > 2_000L) return null
            val deltaX = (-yawRadPerSec * dtSec * smoothedDist).coerceIn(-0.025f, 0.025f)
            gyroLeadX = (gyroLeadX + deltaX).coerceIn(-0.08f, 0.08f)
            val candidateX = (smoothedX + gyroLeadX).coerceIn(-0.20f, 0.20f)
            if (abs(candidateX - publishedX) < 0.005f) return null
            publishedX = candidateX
            return LiveHeadPose(
                active = true,
                faceDetected = true,
                xMeters = publishedX,
                distMeters = publishedDist,
                updatedAtMs = nowMs,
            )
        }

        /**
         * Called when no face is currently visible (e.g. dark movie scene).
         * Holds the last seen pose for 60 seconds, then smoothly returns to center over 20 seconds.
         */
        fun onFaceLost(nowMs: Long): LiveHeadPose {
            if (!hasSeenFace) {
                return LiveHeadPose(
                    active = true,
                    faceDetected = false,
                    xMeters = 0f,
                    distMeters = fallbackDistMeters,
                    updatedAtMs = nowMs,
                )
            }
            velX = 0f
            velDist = 0f
            gyroLeadX = 0f
            val elapsedMs = (nowMs - lastFaceSeenMs).coerceAtLeast(0L)
            return if (elapsedMs <= 60_000L) {
                LiveHeadPose(
                    active = true,
                    faceDetected = false,
                    xMeters = publishedX,
                    distMeters = publishedDist,
                    updatedAtMs = nowMs,
                )
            } else {
                val frac = ((elapsedMs - 60_000L) / 20_000f).coerceIn(0f, 1f)
                val x = publishedX * (1f - frac)
                val d = publishedDist + (fallbackDistMeters - publishedDist) * frac
                if (frac >= 1f) {
                    hasSeenFace = false
                    publishedX = 0f
                    publishedDist = fallbackDistMeters
                    smoothedX = 0f
                    smoothedDist = fallbackDistMeters
                }
                LiveHeadPose(
                    active = true,
                    faceDetected = false,
                    xMeters = x,
                    distMeters = d,
                    updatedAtMs = nowMs,
                )
            }
        }

        fun reset() {
            hasSeenFace = false
            smoothedX = 0f
            smoothedDist = fallbackDistMeters
            lastRawX = 0f
            velX = 0f
            velDist = 0f
            gyroLeadX = 0f
            publishedX = 0f
            publishedDist = fallbackDistMeters
            lastFaceSeenMs = 0L
        }
    }

    private val lock = Any()
    private var running = false
    private var bgThread: HandlerThread? = null
    private var bgHandler: Handler? = null
    private var imageReader: ImageReader? = null
    private var cameraDevice: CameraDevice? = null
    private var captureSession: CameraCaptureSession? = null
    private var sensorManager: SensorManager? = null
    private var gyroListener: SensorEventListener? = null
    private var displayManager: DisplayManager? = null
    private var displayListener: DisplayManager.DisplayListener? = null
    @Volatile
    private var cachedDisplayRotation: Int = Surface.ROTATION_0
    private var swPixels: IntArray? = null
    private var swBitmap: Bitmap? = null
    private var swDetector: FaceDetector? = null
    private val swFaces: Array<FaceDetector.Face?> = arrayOfNulls(1)
    private val swMidPoint = android.graphics.PointF()
    private var swWidth = 0
    private var swHeight = 0
    private val smoother = HeadPoseSmoother()

    @Volatile
    private var landscapeFlag: Boolean = true

    fun updateOrientationAndFallback(isLandscape: Boolean, fallbackDistMeters: Float) {
        landscapeFlag = isLandscape
        smoother.updateFallbackDist(fallbackDistMeters)
    }

    fun updateAudioLatencyMs(latencyMs: Float) {
        smoother.updateAudioLatencyMs(latencyMs)
    }

    @SuppressLint("MissingPermission")
    fun start(
        context: Context,
        isLandscape: Boolean,
        fallbackDistMeters: Float,
        onPose: (LiveHeadPose) -> Unit,
    ): Boolean {
        synchronized(lock) {
            if (running) {
                updateOrientationAndFallback(isLandscape, fallbackDistMeters)
                return true
            }
            val granted = ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) ==
                PackageManager.PERMISSION_GRANTED
            if (!granted) return false

            val cameraManager = context.getSystemService(Context.CAMERA_SERVICE) as? CameraManager ?: return false
            val frontId = runCatching {
                cameraManager.cameraIdList.firstOrNull { id ->
                    cameraManager.getCameraCharacteristics(id)
                        .get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_FRONT
                }
            }.getOrNull() ?: return false

            val chars = runCatching { cameraManager.getCameraCharacteristics(frontId) }.getOrNull() ?: return false
            val activeRect: Rect = chars.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)
                ?: Rect(0, 0, 1280, 960)
            val focalMm = chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull()
            val physicalSize = chars.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
            val sensorOrientation = chars.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 270

            val hwIntrinsics = FrontCameraDistanceMeasurer.computeOpticalIntrinsics(
                focalLengthMm = focalMm,
                sensorWidthMm = physicalSize?.width,
                activeWidthPx = activeRect.width(),
                activeHeightPx = activeRect.height(),
                sensorOrientationDeg = sensorOrientation,
            )

            val readerW = 320
            val readerH = 240
            val swIntrinsics = FrontCameraDistanceMeasurer.computeOpticalIntrinsics(
                focalLengthMm = focalMm,
                sensorWidthMm = physicalSize?.width,
                activeWidthPx = readerW,
                activeHeightPx = readerH,
                sensorOrientationDeg = sensorOrientation,
            )

            val modes = chars.get(CameraCharacteristics.STATISTICS_INFO_AVAILABLE_FACE_DETECT_MODES) ?: IntArray(0)
            val faceMode = when {
                modes.contains(CameraMetadata.STATISTICS_FACE_DETECT_MODE_FULL) ->
                    CameraMetadata.STATISTICS_FACE_DETECT_MODE_FULL
                modes.contains(CameraMetadata.STATISTICS_FACE_DETECT_MODE_SIMPLE) ->
                    CameraMetadata.STATISTICS_FACE_DETECT_MODE_SIMPLE
                else -> CameraMetadata.STATISTICS_FACE_DETECT_MODE_OFF
            }

            landscapeFlag = isLandscape
            smoother.reset()
            smoother.updateFallbackDist(fallbackDistMeters)

            val thread = HandlerThread("AuraLiveHeadTrack").apply { start() }
            val handler = Handler(thread.looper)
            val reader = ImageReader.newInstance(readerW, readerH, ImageFormat.YUV_420_888, 2)

            bgThread = thread
            bgHandler = handler
            imageReader = reader
            running = true

            // Zero-permission gyroscope yaw-rate feed-forward (keeps XTC locked during handheld tablet motion)
            val appCtx = context.applicationContext
            val sm = appCtx.getSystemService(Context.SENSOR_SERVICE) as? SensorManager
            val gyro = sm?.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
            if (sm != null && gyro != null) {
                val dm = appCtx.getSystemService(DisplayManager::class.java)
                cachedDisplayRotation = dm?.getDisplay(Display.DEFAULT_DISPLAY)?.rotation ?: Surface.ROTATION_0
                if (dm != null) {
                    val dListener = object : DisplayManager.DisplayListener {
                        override fun onDisplayAdded(displayId: Int) = Unit
                        override fun onDisplayRemoved(displayId: Int) = Unit
                        override fun onDisplayChanged(displayId: Int) {
                            if (displayId == Display.DEFAULT_DISPLAY) {
                                cachedDisplayRotation = dm.getDisplay(Display.DEFAULT_DISPLAY)?.rotation ?: Surface.ROTATION_0
                            }
                        }
                    }
                    displayManager = dm
                    displayListener = dListener
                    runCatching { dm.registerDisplayListener(dListener, handler) }
                }
                var lastGyroNs = 0L
                val gListener = object : SensorEventListener {
                    override fun onSensorChanged(event: SensorEvent) {
                        if (!running) return
                        val ts = event.timestamp
                        if (lastGyroNs == 0L) {
                            lastGyroNs = ts
                            return
                        }
                        val dtSec = (ts - lastGyroNs) * 1e-9f
                        lastGyroNs = ts
                        val rot = cachedDisplayRotation
                        // Map vertical (yaw) axis in screen coordinates across all 4 display rotations
                        val yawRate = when (rot) {
                            Surface.ROTATION_90 -> event.values[0]
                            Surface.ROTATION_180 -> -event.values[1]
                            Surface.ROTATION_270 -> -event.values[0]
                            else -> event.values[1]
                        }
                        val updated = smoother.onGyroYawRate(yawRate, dtSec, System.currentTimeMillis())
                        if (updated != null) {
                            onPose(updated)
                        }
                    }

                    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit
                }
                sensorManager = sm
                gyroListener = gListener
                runCatching { sm.registerListener(gListener, gyro, SensorManager.SENSOR_DELAY_GAME, handler) }
            }

            var lastProcessMs = 0L
            var lastHwFaceMs = 0L

            reader.setOnImageAvailableListener({ r ->
                val img = runCatching { r.acquireLatestImage() }.getOrNull() ?: return@setOnImageAvailableListener
                try {
                    val now = System.currentTimeMillis()
                    // Software fallback only if hardware face detector hasn't seen a face in > 600 ms
                    if (running && now - lastHwFaceMs > 600L && now - lastProcessMs >= 200L) {
                        lastProcessMs = now
                        val est = detectSoftwareFace(img, swIntrinsics, landscapeFlag)
                        val pose = if (est != null) {
                            smoother.onFaceDetected(est.headOffsetMeters.toFloat(), est.distMeters.toFloat(), now)
                        } else {
                            smoother.onFaceLost(now)
                        }
                        onPose(pose)
                    }
                } finally {
                    runCatching { img.close() }
                }
            }, handler)

            val stateCb = object : CameraDevice.StateCallback() {
                override fun onOpened(camera: CameraDevice) {
                    synchronized(lock) {
                        if (!running) {
                            runCatching { camera.close() }
                            return
                        }
                        cameraDevice = camera
                    }
                    runCatching {
                        val reqBuilder = camera.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
                            addTarget(reader.surface)
                            if (faceMode != CameraMetadata.STATISTICS_FACE_DETECT_MODE_OFF) {
                                set(CaptureRequest.STATISTICS_FACE_DETECT_MODE, faceMode)
                            }
                            set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO)
                            set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
                        }
                        @Suppress("DEPRECATION")
                        camera.createCaptureSession(
                            listOf(reader.surface),
                            object : CameraCaptureSession.StateCallback() {
                                override fun onConfigured(session: CameraCaptureSession) {
                                    synchronized(lock) {
                                        if (!running) {
                                            runCatching { session.close() }
                                            return
                                        }
                                        captureSession = session
                                    }
                                    runCatching {
                                        session.setRepeatingRequest(
                                            reqBuilder.build(),
                                            object : CameraCaptureSession.CaptureCallback() {
                                                override fun onCaptureCompleted(
                                                    s: CameraCaptureSession,
                                                    request: CaptureRequest,
                                                    result: TotalCaptureResult,
                                                ) {
                                                    if (!running) return
                                                    val now = System.currentTimeMillis()
                                                    if (now - lastProcessMs < 65L) return // ~15 Hz hardware ISP rate
                                                    lastProcessMs = now

                                                    val faces = result.get(CaptureResult.STATISTICS_FACES)
                                                    val primary = faces?.maxByOrNull { f ->
                                                        f.bounds.width().toLong() * f.bounds.height().toLong()
                                                    }
                                                    if (primary != null) {
                                                        val b = primary.bounds
                                                        val lEye: Point? = primary.leftEyePosition
                                                        val rEye: Point? = primary.rightEyePosition
                                                        val est = FrontCameraDistanceMeasurer.computeGeometryFromFace(
                                                            intrinsics = hwIntrinsics,
                                                            leftEyeX = lEye?.x?.toFloat(),
                                                            leftEyeY = lEye?.y?.toFloat(),
                                                            rightEyeX = rEye?.x?.toFloat(),
                                                            rightEyeY = rEye?.y?.toFloat(),
                                                            boundsLeft = b.left.toFloat(),
                                                            boundsTop = b.top.toFloat(),
                                                            boundsRight = b.right.toFloat(),
                                                            boundsBottom = b.bottom.toFloat(),
                                                            isLandscape = landscapeFlag,
                                                        )
                                                        if (est != null) {
                                                            lastHwFaceMs = now
                                                            onPose(
                                                                smoother.onFaceDetected(
                                                                    est.headOffsetMeters.toFloat(),
                                                                    est.distMeters.toFloat(),
                                                                    now,
                                                                )
                                                            )
                                                            return
                                                        }
                                                    }
                                                    onPose(smoother.onFaceLost(now))
                                                }
                                            },
                                            handler,
                                        )
                                    }
                                }

                                override fun onConfigureFailed(session: CameraCaptureSession) {
                                    stop()
                                }
                            },
                            handler,
                        )
                    }.onFailure {
                        stop()
                    }
                }

                override fun onDisconnected(camera: CameraDevice) {
                    runCatching { camera.close() }
                    stop()
                }

                override fun onError(camera: CameraDevice, error: Int) {
                    runCatching { camera.close() }
                    stop()
                }
            }

            return runCatching {
                cameraManager.openCamera(frontId, stateCb, handler)
                true
            }.getOrElse {
                stop()
                false
            }
        }
    }

    fun stop() {
        synchronized(lock) {
            running = false
            gyroListener?.let { listener ->
                runCatching { sensorManager?.unregisterListener(listener) }
            }
            gyroListener = null
            sensorManager = null
            displayListener?.let { listener ->
                runCatching { displayManager?.unregisterDisplayListener(listener) }
            }
            displayListener = null
            displayManager = null
            runCatching { captureSession?.stopRepeating() }
            runCatching { captureSession?.close() }
            captureSession = null
            runCatching { cameraDevice?.close() }
            cameraDevice = null
            runCatching { imageReader?.close() }
            imageReader = null
            runCatching { bgThread?.quitSafely() }
            bgThread = null
            bgHandler = null
            runCatching { swBitmap?.recycle() }
            swBitmap = null
            swPixels = null
            swDetector = null
            swFaces[0] = null
            swWidth = 0
            swHeight = 0
            smoother.reset()
        }
    }

    private fun detectSoftwareFace(
        image: Image,
        intrinsics: FrontCameraDistanceMeasurer.OpticalIntrinsics,
        isLandscape: Boolean,
    ): FrontCameraDistanceMeasurer.FaceGeometryEstimate? {
        val w = image.width
        val h = image.height
        val evenW = w and 0xFFFE
        if (evenW < 64 || h < 64) return null
        val yPlane = image.planes.firstOrNull() ?: return null
        val yBuf = yPlane.buffer
        val rowStride = yPlane.rowStride
        val pixStride = yPlane.pixelStride

        val needAlloc = swBitmap == null || swPixels == null || swDetector == null || swWidth != evenW || swHeight != h
        if (needAlloc) {
            runCatching { swBitmap?.recycle() }
            swPixels = IntArray(evenW * h)
            swBitmap = Bitmap.createBitmap(evenW, h, Bitmap.Config.RGB_565)
            swDetector = FaceDetector(evenW, h, 1)
            swWidth = evenW
            swHeight = h
        }
        val pixels = swPixels ?: return null
        val bmp = swBitmap ?: return null
        val detector = swDetector ?: return null

        val yLimit = yBuf.limit()
        for (row in 0 until h) {
            val rowOff = row * rowStride
            val dstOff = row * evenW
            for (col in 0 until evenW) {
                val idx = rowOff + col * pixStride
                val y = if (idx < yLimit) (yBuf.get(idx).toInt() and 0xFF) else 0
                pixels[dstOff + col] = (0xFF shl 24) or (y shl 16) or (y shl 8) or y
            }
        }
        bmp.setPixels(pixels, 0, evenW, 0, 0, evenW, h)
        swFaces[0] = null
        val count = detector.findFaces(bmp, swFaces)
        val face = if (count > 0) swFaces[0] else null
        if (face == null || face.confidence() < 0.35f) return null
        val mid = swMidPoint
        face.getMidPoint(mid)
        val eyeDist = face.eyesDistance()
        if (eyeDist < 8f) return null
        val halfEye = eyeDist * 0.5f
        return FrontCameraDistanceMeasurer.computeGeometryFromFace(
            intrinsics = intrinsics,
            leftEyeX = mid.x - halfEye,
            leftEyeY = mid.y,
            rightEyeX = mid.x + halfEye,
            rightEyeY = mid.y,
            boundsLeft = mid.x - eyeDist * 1.15f,
            boundsTop = mid.y - eyeDist * 1.15f,
            boundsRight = mid.x + eyeDist * 1.15f,
            boundsBottom = mid.y + eyeDist * 1.15f,
            isLandscape = isLandscape,
        )
    }
}
