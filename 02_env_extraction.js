var arkPts     = ee.FeatureCollection('users/kouchihayoub17/Ark_Pts_2021_Final10k');
var calPts     = ee.FeatureCollection('users/kouchihayoub17/Cal_Pts_2021_Final10k');
var climateImg = ee.Image('users/kouchihayoub17/Climate_108Band_2021');

var elevation = ee.Image('USGS/3DEP/10m')
                  .select('elevation').rename('elevation');
var landforms = ee.Image('CSP/ERGo/1_0/Global/ALOS_landforms')
                  .select('constant').rename('landform_class');
var soilPh    = ee.Image('OpenLandMap/SOL/SOL_PH-H2O_USDA-4C1A2A_M/v02')
                  .select('b0').rename('soil_ph');
var soilOc    = ee.Image('OpenLandMap/SOL/SOL_ORGANIC-CARBON_USDA-6A1C_M/v02')
                  .select('b0').rename('soil_oc');
var soilTex   = ee.Image('OpenLandMap/SOL/SOL_TEXTURE-CLASS_USDA-TT_M/v02')
                  .select('b0').rename('soil_texture');

var staticEnv    = ee.Image.cat([elevation, landforms, soilPh, soilOc, soilTex]);
var fullEnvImage = ee.Image.cat([staticEnv, climateImg]);

var gapFilledEnv = fullEnvImage.unmask(
  fullEnvImage.focal_mean(1, 'square', 'pixels')
);

function extractCovariates(samplePts) {
  return gapFilledEnv.sampleRegions({
    collection : samplePts,
    scale      : 30,
    tileScale  : 16,
    geometries : true
  });
}

print('Extracting environmental covariates at 10,000 points per state...');
var arkEnv = extractCovariates(arkPts);
var calEnv = extractCovariates(calPts);

Export.table.toDrive({
  collection : arkEnv,
  description: 'MCTNet_Arkansas_2021_Env_Covariates_Final10k',
  folder     : 'MCTNet_CropMapping',
  fileFormat : 'CSV'
});

Export.table.toDrive({
  collection : calEnv,
  description: 'MCTNet_California_2021_Env_Covariates_Final10k',
  folder     : 'MCTNet_CropMapping',
  fileFormat : 'CSV'
});
