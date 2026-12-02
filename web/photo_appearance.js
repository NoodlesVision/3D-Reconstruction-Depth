import * as THREE from 'three';

const views = ['F', 'L', 'R'];

export async function loadPhotoAppearance() {
  const map = await new THREE.TextureLoader().loadAsync(new URL('./appearance.png', import.meta.url).href);
  if (map.image.width % 3 || map.image.height < 2) throw Error('光色图集尺寸无效。');
  map.colorSpace = THREE.NoColorSpace;
  map.generateMipmaps = false;
  map.minFilter = map.magFilter = THREE.LinearFilter;
  const half = new THREE.Vector2(1.5 / map.image.width, .5 / map.image.height);
  const weights = new THREE.Vector3();
  const dir = new THREE.Vector3(), ref = new THREE.Vector3();
  return {
    bind(material) {
      const previous = material.onBeforeCompile, key = material.customProgramCacheKey();
      material.onBeforeCompile = function(shader, renderer) {
        const token = '#include <map_fragment>';
        if (!shader.fragmentShader.includes(token)) throw Error('无法在原始材质上应用光色。');
        shader.fragmentShader = shader.fragmentShader.replace(token, token + `
          #ifdef USE_MAP
            vec2 lightUV = clamp(vMapUv, photoHalfTexel, vec2(1.) - photoHalfTexel);
            vec2 uv = vec2(lightUV.x/3., lightUV.y), third = vec2(1./3., 0.);
            vec3 neutral = vec3(128./255.);
            vec3 offset = photoWeights.x * (texture2D(photoLight, uv).rgb - neutral)
                        + photoWeights.y * (texture2D(photoLight, uv + third).rgb - neutral)
                        + photoWeights.z * (texture2D(photoLight, uv + 2.*third).rgb - neutral);
            if (dot(abs(offset),vec3(1.)) > 0.000001) {
              vec3 col = clamp(sRGBTransferOETF(diffuseColor).rgb + offset, 0., 1.);
              diffuseColor.rgb = mix(pow((col + .055)/1.055, vec3(2.4)), col/12.92, vec3(lessThanEqual(col, vec3(.04045))));
            }
          #endif`);
        previous.call(this, shader, renderer);
        shader.fragmentShader = 'uniform sampler2D photoLight;\nuniform vec2 photoHalfTexel;\nuniform vec3 photoWeights;\n' + shader.fragmentShader;
        Object.assign(shader.uniforms, {photoLight:{value:map}, photoHalfTexel:{value:half}, photoWeights:{value:weights}});
      };
      material.customProgramCacheKey = () => 'photo-light-v1:' + key;
    },
    update(camera, capture, selected, poses, enabled, canvas) {
      weights.set(0, 0, 0);
      if (enabled && views.every(v => poses.has(v))) {
        if (capture && views.includes(selected)) {
          weights.setComponent(views.indexOf(selected), 1);
        } else {
          dir.copy(camera.position).normalize();
          const d2 = views.map(v => Math.max(0, 2 - 2*dir.dot(ref.copy(poses.get(v).position).normalize())));
          const angle = THREE.MathUtils.radToDeg(Math.acos(THREE.MathUtils.clamp(1-Math.min(...d2)/2, -1, 1)));
          const w = d2.map(d => 1/Math.max(d, 1e-10)**2);
          weights.fromArray(w).multiplyScalar((1-THREE.MathUtils.smoothstep(angle, 18, 58)) / w.reduce((a,b)=>a+b, 0));
        }
      }
      canvas.dataset.photoWeights = weights.toArray().map(x=>x.toFixed(5)).join(',');
    }
  };
}
