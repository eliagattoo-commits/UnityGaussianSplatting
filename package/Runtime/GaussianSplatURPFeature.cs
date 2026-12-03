// SPDX-License-Identifier: MIT
#if GS_ENABLE_URP

#if !UNITY_6000_0_OR_NEWER
#error Unity Gaussian Splatting URP support only works in Unity 6 or later
#endif

using UnityEngine;
using UnityEngine.Experimental.Rendering;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;
using UnityEngine.Rendering.RenderGraphModule;

namespace GaussianSplatting.Runtime
{
    // Note: I have no idea what is the purpose of ScriptableRendererFeature vs ScriptableRenderPass, which one of those
    // is supposed to do resource management vs logic, etc. etc. Code below "seems to work" but I'm just fumbling along,
    // without understanding any of it.
    //
    // ReSharper disable once InconsistentNaming
    class GaussianSplatURPFeature : ScriptableRendererFeature
    {
#if UNITY_6000_5_OR_NEWER
        [Unity.Scripting.LifecycleManagement.NoAutoStaticsCleanup]
#endif
        class GSRenderPass : ScriptableRenderPass
        {
            const string GaussianSplatRTName = "_GaussianSplatRT";

            const string ProfilerTag = "GaussianSplatRenderGraph";
            static readonly ProfilingSampler s_profilingSampler = new(ProfilerTag);
            static readonly int s_gaussianSplatRT = Shader.PropertyToID(GaussianSplatRTName);

            readonly GaussianSplatTemporalAccumulator m_Temporal = new();

            internal void Reset(Camera camera) => m_Temporal.Reset(camera);
            internal void Dispose() => m_Temporal.Dispose();

            class PassData
            {
                internal UniversalCameraData CameraData;
                internal TextureHandle SourceTexture;
                internal TextureHandle SourceDepth;
                internal TextureHandle GaussianSplatRT;
                internal TextureHandle GaussianSplatDepthRT;
                internal GSRenderPass Pass;
                internal StochasticTemporalFilter Filter;
                internal bool IsSinglePassXR;
                internal int ViewCount;
                internal Matrix4x4 Projection0, View0;
                internal Matrix4x4 Projection1, View1;
                internal int Eye0, TargetSlice0;
                internal int Eye1, TargetSlice1;
                internal int Width, Height;
            }

            public override void RecordRenderGraph(RenderGraph renderGraph, ContextContainer frameData)
            {
                using var builder = renderGraph.AddUnsafePass(ProfilerTag, out PassData passData);

                var cameraData = frameData.Get<UniversalCameraData>();
                var resourceData = frameData.Get<UniversalResourceData>();

                RenderTextureDescriptor rtDesc = cameraData.cameraTargetDescriptor;
                // scratch color/depth are 2D for the current eye. note that camera targets
                // can be arrays even in multi-pass
                rtDesc.dimension = TextureDimension.Tex2D;
                rtDesc.volumeDepth = 1;
                rtDesc.vrUsage = VRTextureUsage.None;
                rtDesc.depthBufferBits = 0;
                rtDesc.msaaSamples = 1;
                rtDesc.graphicsFormat = GraphicsFormat.R16G16B16A16_SFloat;
                var textureHandle = UniversalRenderer.CreateRenderGraphTexture(renderGraph, rtDesc, GaussianSplatRTName, true);

                var filter = GaussianSplatRenderingOptions.instance.temporalFilter;
                bool isSinglePassXR = cameraData.xr.enabled && cameraData.xr.singlePassEnabled;
                int viewCount = isSinglePassXR ? Mathf.Min(cameraData.xr.viewCount, 2) : 1;

                passData.Pass = this;
                passData.Filter = filter;
                passData.IsSinglePassXR = isSinglePassXR;
                passData.ViewCount = viewCount;
                passData.Projection0 = GL.GetGPUProjectionMatrix(cameraData.GetProjectionMatrix(0), true);
                passData.View0 = cameraData.GetViewMatrix(0);
                passData.Eye0 = cameraData.xr.enabled ? (isSinglePassXR ? 1 : cameraData.xr.multipassId + 1) : 0;
                passData.TargetSlice0 = cameraData.xr.enabled ? (isSinglePassXR ? 0 : cameraData.xr.GetTextureArraySlice()) : -1;

                if (isSinglePassXR && viewCount > 1)
                {
                    passData.Projection1 = GL.GetGPUProjectionMatrix(cameraData.GetProjectionMatrix(1), true);
                    passData.View1 = cameraData.GetViewMatrix(1);
                    passData.Eye1 = 2;
                    passData.TargetSlice1 = 1;
                }

                passData.Width = rtDesc.width;
                passData.Height = rtDesc.height;
                if (filter == StochasticTemporalFilter.Reprojected)
                {
                    rtDesc.graphicsFormat = GraphicsFormat.R32_SFloat;
                    passData.GaussianSplatDepthRT = UniversalRenderer.CreateRenderGraphTexture(renderGraph, rtDesc, "_GaussianSplatDepthRT", true);
                    builder.UseTexture(passData.GaussianSplatDepthRT, AccessFlags.ReadWrite);
                }
                if (filter != StochasticTemporalFilter.None)
                {
                    var history0 = m_Temporal.Prepare(cameraData.camera, rtDesc.width, rtDesc.height, passData.Eye0);
                    builder.UseTexture(renderGraph.ImportTexture(history0.previousHandle), AccessFlags.ReadWrite);
                    builder.UseTexture(renderGraph.ImportTexture(history0.nextHandle), AccessFlags.ReadWrite);
                    if (isSinglePassXR && viewCount > 1)
                    {
                        var history1 = m_Temporal.Prepare(cameraData.camera, rtDesc.width, rtDesc.height, passData.Eye1);
                        builder.UseTexture(renderGraph.ImportTexture(history1.previousHandle), AccessFlags.ReadWrite);
                        builder.UseTexture(renderGraph.ImportTexture(history1.nextHandle), AccessFlags.ReadWrite);
                    }
                }
                else
                    m_Temporal.Reset(cameraData.camera);

                passData.CameraData = cameraData;
                passData.SourceTexture = resourceData.activeColorTexture;
                passData.SourceDepth = resourceData.activeDepthTexture;
                passData.GaussianSplatRT = textureHandle;

                builder.UseTexture(resourceData.activeColorTexture, AccessFlags.ReadWrite);
                builder.UseTexture(resourceData.activeDepthTexture, AccessFlags.ReadWrite);
                builder.UseTexture(textureHandle, AccessFlags.ReadWrite);
                builder.AllowGlobalStateModification(true);
                builder.AllowPassCulling(false);
                builder.SetRenderFunc(static (PassData data, UnsafeGraphContext context) =>
                {
                    var commandBuffer = CommandBufferHelpers.GetNativeCommandBuffer(context.cmd);
                    using var _ = new ProfilingScope(commandBuffer, s_profilingSampler);
                    var system = GaussianSplatRenderSystem.instance;
                    var camera = data.CameraData.camera;

                    for (int viewIdx = 0; viewIdx < data.ViewCount; viewIdx++)
                    {
                        Matrix4x4 projection = viewIdx == 0 ? data.Projection0 : data.Projection1;
                        Matrix4x4 view = viewIdx == 0 ? data.View0 : data.View1;
                        int eye = viewIdx == 0 ? data.Eye0 : data.Eye1;
                        int targetSlice = viewIdx == 0 ? data.TargetSlice0 : data.TargetSlice1;

                        commandBuffer.SetGlobalTexture(s_gaussianSplatRT, data.GaussianSplatRT);
                        commandBuffer.SetGlobalVector(GaussianSplatRenderer.Props.CameraTargetTextureTexelSize, Vector4.zero);
                        RenderTargetIdentifier cameraDepth = data.SourceDepth;
                        cameraDepth = new RenderTargetIdentifier(cameraDepth, 0, CubemapFace.Unknown, targetSlice);
                        if (data.Filter == StochasticTemporalFilter.Reprojected)
                        {
                            commandBuffer.SetGlobalTexture(GaussianSplatRenderer.Props.GaussianSplatDepthRT, data.GaussianSplatDepthRT);
                            CoreUtils.SetRenderTarget(commandBuffer,
                                new RenderTargetIdentifier[] { data.GaussianSplatRT, data.GaussianSplatDepthRT },
                                cameraDepth, ClearFlag.Color, Color.clear);
                        }
                        else
                            CoreUtils.SetRenderTarget(commandBuffer, data.GaussianSplatRT, cameraDepth, ClearFlag.Color, Color.clear);

                        commandBuffer.SetViewport(new Rect(0, 0, data.Width, data.Height));
                        Material matComposite = system.SortAndRenderSplats(camera, commandBuffer, projection, data.Width, data.Height, view);
                        commandBuffer.BeginSample(GaussianSplatRenderSystem.s_ProfCompose);
                        if (data.Filter != StochasticTemporalFilter.None)
                        {
                            var filtered = data.Pass.m_Temporal.Accumulate(commandBuffer, camera, matComposite, system.GetTemporalSceneHash(),
                                data.Filter, data.Width, data.Height, projection * view, eye, view);
                            commandBuffer.SetGlobalTexture(s_gaussianSplatRT, filtered);
                        }
                        RenderTargetIdentifier cameraColor = data.SourceTexture;
                        cameraColor = new RenderTargetIdentifier(cameraColor, 0, CubemapFace.Unknown, targetSlice);
                        CoreUtils.SetRenderTarget(commandBuffer, cameraColor);
                        commandBuffer.SetViewport(new Rect(0, 0, data.Width, data.Height));
                        commandBuffer.DrawProcedural(Matrix4x4.identity, matComposite, 0, MeshTopology.Triangles, 3);
                        commandBuffer.EndSample(GaussianSplatRenderSystem.s_ProfCompose);
                    }
                });
            }
        }

        GSRenderPass m_Pass;
        bool m_HasCamera;

        public override void Create()
        {
            m_Pass?.Dispose();
            m_Pass = new GSRenderPass
            {
                renderPassEvent = RenderPassEvent.BeforeRenderingTransparents,
                requiresIntermediateTexture = true
            };
        }

        public override void OnCameraPreCull(ScriptableRenderer renderer, in CameraData cameraData)
        {
            m_HasCamera = false;
            var system = GaussianSplatRenderSystem.instance;
            if (!system.GatherSplatsForCamera(cameraData.camera))
            {
                m_Pass.Reset(cameraData.camera);
                return;
            }

            m_HasCamera = true;
        }

        public override void AddRenderPasses(ScriptableRenderer renderer, ref RenderingData renderingData)
        {
            if (!m_HasCamera)
                return;
            renderer.EnqueuePass(m_Pass);
        }

        protected override void Dispose(bool disposing)
        {
            m_Pass?.Dispose();
            m_Pass = null;
        }
    }
}

#endif // #if GS_ENABLE_URP
