Shader "GlimpseOfAMemory/HandSilhouette"
{
    Properties
    {
        _RimColor ("Border Color", Color) = (0.88, 0.88, 0.90, 0.85)
        _FillColor ("Fill Color", Color) = (0.08, 0.08, 0.09, 0.62)
        _RimPower ("Border Falloff", Range(0.5, 8.0)) = 3.2
        _Opacity ("Opacity", Range(0, 1)) = 1.0
        _WristPosWS ("Wrist World Pos", Vector) = (0, 0, 0, 0)
        _WristDirWS ("Wrist To Palm Dir", Vector) = (0, 0, 1, 0)
        _WristFadeStart ("Wrist Fade Start", Float) = -0.015
        _WristFadeEnd ("Wrist Fade End", Float) = 0.065
    }

    SubShader
    {
        Tags
        {
            "RenderPipeline" = "UniversalPipeline"
            "RenderType" = "Transparent"
            "Queue" = "Transparent+50"
        }

        // Pass 1: Depth prepass writes outer shell depth so overlapping hand fingers/palm have zero double-alpha seams.
        Pass
        {
            Name "DepthPrepass"
            ColorMask 0
            ZWrite On
            ZTest LEqual
            Cull Back

            HLSLPROGRAM
            #pragma vertex vertDepth
            #pragma fragment fragDepth
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"

            struct Attributes
            {
                float4 positionOS : POSITION;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            struct Varyings
            {
                float4 positionHCS : SV_POSITION;
                UNITY_VERTEX_OUTPUT_STEREO
            };

            Varyings vertDepth(Attributes input)
            {
                Varyings output;
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(output);
                output.positionHCS = TransformObjectToHClip(input.positionOS.xyz);
                return output;
            }

            half4 fragDepth(Varyings input) : SV_Target
            {
                return 0;
            }
            ENDHLSL
        }

        // Pass 2: Meta Quest style translucent charcoal fill, soft light rim, and smooth wrist fade.
        Pass
        {
            Name "SilhouetteForward"
            Tags { "LightMode" = "UniversalForward" }
            ZWrite Off
            ZTest Equal
            Cull Back
            Blend SrcAlpha OneMinusSrcAlpha, One OneMinusSrcAlpha

            HLSLPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"

            struct Attributes
            {
                float4 positionOS : POSITION;
                float3 normalOS : NORMAL;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            struct Varyings
            {
                float4 positionHCS : SV_POSITION;
                float3 positionWS : TEXCOORD0;
                float3 normalWS : TEXCOORD1;
                UNITY_VERTEX_OUTPUT_STEREO
            };

            CBUFFER_START(UnityPerMaterial)
                half4 _RimColor;
                half4 _FillColor;
                half _RimPower;
                half _Opacity;
                float4 _WristPosWS;
                float4 _WristDirWS;
                float _WristFadeStart;
                float _WristFadeEnd;
            CBUFFER_END

            Varyings vert(Attributes input)
            {
                Varyings output;
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(output);

                output.positionWS = TransformObjectToWorld(input.positionOS.xyz);
                output.positionHCS = TransformWorldToHClip(output.positionWS);
                output.normalWS = TransformObjectToWorldNormal(input.normalOS);
                return output;
            }

            half4 frag(Varyings input) : SV_Target
            {
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(input);

                float3 normalWS = normalize(input.normalWS);
                float3 viewDirWS = normalize(GetWorldSpaceViewDir(input.positionWS));
                float fresnel = pow(saturate(1.0 - saturate(dot(normalWS, viewDirWS))), _RimPower);
                float rim = smoothstep(0.18, 0.85, fresnel);

                float wristProj = dot(input.positionWS - _WristPosWS.xyz, _WristDirWS.xyz);
                float wristFade = lerp(1.0, smoothstep(_WristFadeStart, _WristFadeEnd, wristProj), saturate(_WristDirWS.w));

                half3 color = lerp(_FillColor.rgb, _RimColor.rgb, rim);
                half alpha = lerp(_FillColor.a, _RimColor.a, rim) * _Opacity * wristFade;
                return half4(color, alpha);
            }
            ENDHLSL
        }
    }
}
