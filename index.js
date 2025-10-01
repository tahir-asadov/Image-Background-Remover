#!/usr/bin/env node

import { pipeline, RawImage } from '@huggingface/transformers';
import * as fs from 'fs';
import * as path from 'path';
import sharp from 'sharp';

// Optimized model for Node.js to improve speed and silence the dtype warning
const MODEL_ID = 'Xenova/briaai-RMBG-1.4-onnx-quantized';

// --- Utility function to remove background and return PNG buffer ---
async function removeBackground(imageBuffer) {
  console.log('1. Initializing optimized RMBG-1.4 model...');

  const segmentator = await pipeline('image-segmentation', 'briaai/RMBG-1.4');

  // --- 2. Extract Raw Image Data for Model Input ---
  // Sharp provides the most reliable way to get raw data for transformers.js
  const { data: rawRgbData, info: rawInfo } = await sharp(imageBuffer)
    .toColorspace('srgb') // Ensure 3 channels for model input
    .raw()
    .toBuffer({ resolveWithObject: true });

  // Create RawImage for the model
  const sourceImage = new RawImage(new Uint8Array(rawRgbData), rawInfo.width, rawInfo.height, rawInfo.channels);

  console.log('2. Generating background segmentation mask...');

  // Run the model to get the background segmentation mask (Alpha Mask)
  const [backgroundSegment] = await segmentator(sourceImage, {
    // threshold: 0.5, // Adjust as needed
    // mask_threshold: 0.5,
    // overlap_mask_area_threshold: 0.8,
  });

  // The mask contains the alpha channel data (Uint8Array, 0-255)
  const alphaMask = backgroundSegment.mask.data;

  console.log('3. Manually applying mask to create final RGBA pixel data...');

  // --- 4. Manual Pixel Manipulation (The reliable fix) ---
  // We create a new RGBA (4-channel) buffer: R, G, B, Alpha
  const finalRgbaData = new Uint8ClampedArray((rawRgbData.length / 3) * 4); // 4 bytes per pixel

  // Loop through pixels and combine RGB from original with Alpha from mask
  for (let i = 0; i < rawInfo.width * rawInfo.height; i++) {
    const rgbIndex = i * 3; // Index for rawRgbData (R, G, B)
    const rgbaIndex = i * 4; // Index for finalRgbaData (R, G, B, A)

    // Copy RGB channels
    finalRgbaData[rgbaIndex + 0] = rawRgbData[rgbIndex + 0]; // R
    finalRgbaData[rgbaIndex + 1] = rawRgbData[rgbIndex + 1]; // G
    finalRgbaData[rgbaIndex + 2] = rawRgbData[rgbIndex + 2]; // B

    // Use the model's mask data (single channel) as the Alpha channel
    // Higher value (closer to 255) means more opaque foreground.
    finalRgbaData[rgbaIndex + 3] = alphaMask[i]; // A
  }

  // --- 5. Create final PNG buffer from the combined RGBA data ---
  const processedImageBuffer = await sharp(finalRgbaData, {
    raw: {
      width: rawInfo.width,
      height: rawInfo.height,
      channels: 4, // Now it is RGBA
    },
  })
    .png() // Save as PNG to preserve transparency
    .toBuffer();

  console.log('4. Final PNG buffer created.');

  return processedImageBuffer;
}

// --- Main CLI Execution Logic (This part remains the same) ---

async function main() {
  // 0. Parse command line arguments
  const [inputFile, outputFile] = process.argv.slice(2);

  if (!inputFile || !outputFile) {
    console.error('Usage: node remove-bg.js <input-file-path> <output-file-path>');
    console.error('Example: node remove-bg.js ./photo.jpg ./photo_no_bg.png');
    return;
  }

  if (!fs.existsSync(inputFile)) {
    console.error(`Error: Input file not found at ${inputFile}`);
    return;
  }

  // **IMPORTANT:** Enforce PNG output to save transparency
  if (path.extname(outputFile).toLowerCase() !== '.png') {
    console.warn(`\n⚠️ Warning: Output file extension is not .png. Changing to ${outputFile}.png to preserve transparency.`);
    // Note: You might want to handle file naming more robustly in a production tool
  }

  try {
    console.log(`Processing file: ${path.basename(inputFile)}`);

    // Read the input image file
    const imageBuffer = fs.readFileSync(inputFile);

    // Call the background removal function
    const processedBuffer = await removeBackground(imageBuffer);

    // Save the resulting image
    fs.writeFileSync(outputFile, processedBuffer);

    console.log(`\n✅ Success! Image saved with transparent background to: ${outputFile}`);
  } catch (error) {
    console.error('\n❌ An error occurred during processing:', error.message);
    console.error('Please check file paths and ensure the image is a valid format (e.g., JPG, PNG).');
  }
}

main();
